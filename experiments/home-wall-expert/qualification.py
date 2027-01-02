"""Declare once, run or resume unattempted cases, and audit a complete matrix.

A started case without a final record is incomplete. A failing attempt is
never run again in the same block. The process pool is foreground only.
"""

import argparse
import fcntl
import json
import os
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, wait
from dataclasses import asdict
from pathlib import Path

import numpy as np

from assessment import Case, ProcPool, manifest, safe_run, wilson
from audit_contact import confirmed_correction, require_correction
from evidence import dumps, sha256, verify
from expert import VERSION
from protocol import build, cases_and_ranges
from query_check import verify_pairs


def root():
    return Path(os.environ["WALL_RUN"]) / "matrix"


def identity():
    snapshot = Path(os.environ["FROZEN"])
    source = Path(__file__).with_name("simulator.sha256")
    lines = source.read_text().strip().splitlines()
    if len(lines) != 304:
        raise ValueError("unexpected simulator snapshot")
    for line in lines:
        h, name = line.split(maxsplit=1)
        if sha256(snapshot / name) != h:
            raise ValueError("simulator file changed " + name)
    return dict(manifest=sha256(source), files=len(lines), python=os.sys.version, numpy=np.__version__)


def folder_for(name):
    if name in ("", ".", "..") or Path(name).name != name:
        raise ValueError("use a simple matrix label")
    return root() / name


def write_once(file, value):
    with file.open("x") as out:
        out.write(dumps(value) + "\n")
        out.flush()
        os.fsync(out.fileno())


def declare(name, block, pilot_size):
    folder = folder_for(name)
    if folder.exists():
        raise FileExistsError(folder)
    pilot = pilot_size is not None
    if pilot and not 1 <= pilot_size <= 100:
        raise ValueError("pilot size outside 1..100")
    params = identity()
    rows = list(build(block, pilot=pilot, size=pilot_size or 100))
    cases, ranges = cases_and_ranges(rows)
    if not pilot:
        reserved = root() / "_reserved"
        reserved.mkdir(parents=True, exist_ok=True)
        write_once(reserved / f"{block:02d}.json", dict(name=name, block=block, time=time.time()))
    manifest(folder, cases)
    (folder / "started").mkdir()
    (folder / "completed").mkdir()
    record = dict(
        pilot=pilot,
        block=block,
        ranges=ranges,
        identity=params,
        source_manifest=sha256(folder / "run.json"),
        n=len(cases),
        pilot_size=pilot_size,
    )
    write_once(folder / "matrix.json", record)
    print(name, len(rows), "rows", len(cases), "cases", "pilot" if pilot else "sealed")


def read(folder, *, live=False):
    plan = json.loads((folder / "matrix.json").read_text())
    mfile = folder / "run.json"
    if sha256(mfile) != plan["source_manifest"]:
        raise ValueError("run header changed")
    m = json.loads(mfile.read_text())
    if sha256(folder / "cases.jsonl") != m["manifest"]:
        raise ValueError("matrix manifest changed")
    if live and m["version"] != VERSION:
        raise ValueError(f"Resume with {m['version']}, not {VERSION}")
    for fname, h in m["source"].items():
        if sha256(folder / "src" / fname) != h:
            raise ValueError("snapshot mismatch " + fname)
        if live and (fname.endswith(".py") or fname in ("plant_fir.npz", "run", "simulator.sha256")):
            if sha256(Path(fname)) != h:
                raise ValueError("resume from frozen src directory")
    if live and identity() != plan["identity"]:
        raise ValueError("runtime changed")
    items = [json.loads(l) for l in (folder / "cases.jsonl").read_text().splitlines()]
    if len(items) != plan["n"]:
        raise ValueError("incorrect case count")
    cases = []
    for v in items:
        if v.get("shape") is not None:
            v["shape"] = tuple(v["shape"])
        if v.get("wall") is not None:
            v["wall"] = tuple(tuple(col) for col in v["wall"])
        cases.append(Case(**v))
    if live:
        intended, ranges = cases_and_ranges(
            build(plan["block"], pilot=plan["pilot"], size=plan["pilot_size"] or 100)
        )
        if cases != intended or ranges != plan["ranges"]:
            raise ValueError("execution plan changed")
    return plan, cases


def attempt(job):
    folder, idx, case, row = job
    ticket = folder / "started" / f"{idx:06d}.json"
    write_once(ticket, dict(idx=idx, row=row, t=time.time(), case=asdict(case)))
    r = safe_run((case, folder, idx, "poses", "deferred", None, True))
    r["row"] = row
    if row.startswith("nudge-"):
        require_correction(folder, r)
    target = folder / "completed" / ticket.name
    tmp = target.with_suffix(".part")
    write_once(tmp, r)
    tmp.rename(target)
    return idx, r["status"]


def execute(folder, workers, limit, rows):
    cfg, cases = read(folder, live=True)
    names = rows or list(cfg["ranges"])
    if not all(k in cfg["ranges"] for k in names):
        raise ValueError("unknown row")
    if workers < 1 or workers > 32 or limit is not None and limit < 1:
        raise ValueError("bad job count")
    jobs = []
    for name in dict.fromkeys(names):
        for i in range(*cfg["ranges"][name]):
            file = f"{i:06d}.json"
            if (folder / "started" / file).exists() or (folder / "completed" / file).exists():
                continue
            jobs.append((folder, i, cases[i], name))
    jobs = jobs[:limit]
    if not jobs:
        print("No unattempted cases in these rows")
        return
    print(len(jobs), "unattempted cases selected", flush=True)
    tally = Counter()
    started = time.monotonic()
    queue = iter(jobs)
    with ProcPool(workers) as pool:
        pending = set()
        try:
            while True:
                while len(pending) < workers:
                    j = next(queue, None)
                    if j is None:
                        break
                    pending.add(pool.submit(attempt, j))
                if not pending:
                    break
                ended, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in ended:
                    _, status = future.result()
                    tally[status] += 1
                n = sum(tally.values())
                if n % 10 == 0 or n == len(jobs):
                    print(
                        f"{n}/{len(jobs)} in {time.monotonic() - started:.1f}s", dict(tally), flush=True
                    )
        finally:
            for f in pending:
                f.cancel()


def report(folder, check):
    plan, cases = read(folder)
    results = {}
    claims = set()
    for path in (folder / "started").glob("*.json"):
        ticket = json.loads(path.read_text())
        idx = ticket["idx"]
        if (
            path.stem != f"{idx:06d}"
            or idx in claims
            or dumps(ticket["case"]) != dumps(asdict(cases[idx]))
        ):
            raise ValueError("bad attempt ticket")
        claims.add(idx)
    for path in (folder / "completed").glob("*.json"):
        r = json.loads(path.read_text())
        i = r["idx"]
        if i in results or i not in claims or dumps(r["case"]) != dumps(asdict(cases[i])):
            raise ValueError("bad result identity")
        if r["status"] not in ("pass", "fail", "incomplete", "invalid"):
            raise ValueError("result class")
        if r["passed"] != (r["status"] == "pass"):
            raise ValueError("pass flag mismatch")
        if check and r["status"] != "invalid":
            if sha256(folder / r["trace"]) != r["sha256"]:
                raise ValueError("trace hash")
            with np.load(folder / r["trace"], allow_pickle=False) as z:
                verify_pairs(r, z["controls"])
                if verify(z) != r["audit"]:
                    raise ValueError("offline verification failed")
                if (
                    r["passed"]
                    and r["row"].startswith("nudge-")
                    and cases[i].event in ("inward", "inward_loaded")
                ):
                    if not confirmed_correction(z, r):
                        raise ValueError("unverified physical correction")
        results[i] = r
    lines = [
        "# Wall evaluation",
        "",
        "This development pilot cannot qualify a controller."
        if plan["pilot"]
        else "Held-out evaluation with separate fixed regressions.",
        "",
        "Intervals use attempted cases. An interrupted attempt is counted separately and remains in the denominator.",
        "",
        "| Row | Scheduled | Attempted | Physical | Pass | Failed | Trigger missed | Invalid | Interrupted | Untested | 95% Wilson |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    table = {}
    for name, (a, b) in plan["ranges"].items():
        subset = [results[i] for i in range(a, b) if i in results]
        n = sum(i in claims for i in range(a, b))
        c = Counter(r["status"] for r in subset)
        if any(r["row"] != name for r in subset):
            raise ValueError("row mismatch")
        low, high = wilson(c["pass"], n) if n else (0.0, 1.0)
        interval = f"{100 * low:.1f}–{100 * high:.1f}%" if n else "—"
        row = dict(
            scheduled=b - a,
            attempted=n,
            physical=sum(r.get("physical_success", False) for r in subset),
            passed=c["pass"],
            failed=c["fail"],
            incomplete=c["incomplete"],
            invalid=c["invalid"],
            interrupted=n - len(subset),
            untested=b - a - n,
        )
        lines.append(f"| {name} | " + " | ".join(map(str, row.values())) + f" | {interval} |")
        table[name] = dict(**row, ci=[low, high] if n else None)
    summary = dict(
        compared_decisions=sum(
            r.get("queries", {}).get("fresh_comparisons", 0) for r in results.values()
        ),
        executed_labels=sum(r.get("queries", {}).get("executed", 0) for r in results.values()),
        pilot=plan["pilot"],
        verified=bool(check),
        scheduled=len(cases),
        attempted=len(claims),
        finished=len(results),
        passes=sum(r["passed"] for r in results.values()),
        all_passed=(
            check
            and not plan["pilot"]
            and len(cases) == len(results)
            and all(r["passed"] for r in results.values())
        ),
    )
    for name, data in [
        ("matrix-report.md", "\n".join(lines) + "\n"),
        ("matrix-summary.json", dumps(dict(**summary, rows=table)) + "\n"),
        ("results.jsonl", "".join(dumps(results[i]) + "\n" for i in sorted(results))),
    ]:
        tmp = folder / (name + ".tmp")
        tmp.write_text(data)
        tmp.replace(folder / name)
    print(dumps(summary))
    return summary


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="action", required=True)
    p = sub.add_parser("declare")
    p.add_argument("label")
    p.add_argument("--block", type=int, required=True)
    p.add_argument("--pilot-size", type=int)
    p = sub.add_parser("resume")
    p.add_argument("label")
    p.add_argument("-j", type=int, default=6)
    p.add_argument("--limit", type=int)
    p.add_argument("--rows")
    p = sub.add_parser("report")
    p.add_argument("label")
    p.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.action == "declare":
        declare(args.label, args.block, args.pilot_size)
        return
    folder = folder_for(args.label)
    with (folder / "coordinator.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "resume":
            execute(folder, args.j, args.limit, args.rows.split(",") if args.rows else None)
        report(folder, getattr(args, "verify", False))


if __name__ == "__main__":
    main()
