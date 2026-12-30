"""Check the published reports, protocol, lineage and optional original checkpoint offline."""
import argparse
import csv
import itertools
import os
from pathlib import Path
import re
import sys
import tempfile

from run import HERE, MODEL_SHA, SIM_REV, TRAINER, VARIANTS, digest, materialize, read

if not __debug__:
    raise SystemExit("Do not disable Python assertions for the release checks.")
REPORTS = HERE / "reports"
os.environ["RUN_DATA"] = str(REPORTS)
sys.path.insert(0, str(TRAINER / "scripts"))
from protocol import CASES, CONFIG, LIMIT, validate


def rows(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def source_checks(record):
    """Check byte identity for files used directly from the canonical snapshot."""
    files = {"scripts/" + name + ".py" for name in (
        "collect", "domains", "learner", "parity", "protocol", "seed_actor", "train"
    )}
    files.add("mesh/jaws.npz")
    files.update(p for p in record["code"] if p.startswith(("assets/", "configs/", "guidance/", "src/")))
    for path in sorted(files):
        assert digest(TRAINER / path) == record["code"][path], path
    # The portable URDF has relative mesh paths. The original env file has a
    # local volume path replaced with $STORAGE. Verify everything else.
    exact = set(record["code"]) - {"env.sh", "mesh/physics.urdf"}
    for path in sorted(exact):
        source = HERE / "archive/canonical" / path
        if not source.is_file():
            source = TRAINER / path
        assert digest(source) == record["code"][path], path
    print(f"Matched {len(exact)} original files, including {len(files)} used directly by the recipe.")


def verify_relabel(record, fork):
    verified_path = REPORTS / "training/verified-0010.json"
    report_path = REPORTS / "training/relabel-0010.json"
    v, t = read(verified_path), read(report_path)
    assert record["relabel"]["checked"] == digest(verified_path)
    assert v["report_sha256"] == digest(report_path) == record["relabel"]["report"]
    assert v["audit_sha256"] == digest(HERE / "audit/lift-followup.csv")
    assert t["script"] == record["code"]["scripts/relabel.py"]
    assert v["parent"] == t["parent"] == record["parent"]["sha256"] == fork
    assert v["windows"] == t["totals"]["windows"] == 12000
    assert v["episodes"] == t["totals"]["episodes"] == 603
    assert v["recovery_cases_matched"] == 590 and t["totals"]["ticks"] == 438459
    assert all(t["by_task"][task]["windows"] == 4000 for task in CASES)


def verify_training(r, row, previous, record):
    if not r:
        assert row["sha256"] == record["initialized"]
        assert all(int(row[name]) == 0 for name in ("unique", "current", "replay", "steps", "updates"))
        return 0
    t = read(REPORTS / f"training/train-{r:04}.json")
    assert t["run"] == (record["parent"]["run"] if r <= 9 else record["run"])
    for name in ("round", "unique", "current", "replay", "steps", "updates", "sha256"):
        assert str(t[name]) == row[name], (r, name)
    assert t["unique"] == 12000 and t["current"] == 24000
    assert t["current"] + t["replay"] == 64 * t["steps"]
    assert len(t["blocks"]) == 5
    for i, block in enumerate(t["blocks"]):
        assert block["block"] == i
        counts = block["counts"]
        assert counts["guaranteed"] == counts["priority"] == 2400
        assert sum(counts.values()) == block["steps"] * 64
        previous += block["steps"]
        assert previous == block["updates"]
    assert previous == t["updates"]
    assert sum(b["counts"].get("history", 0) for b in t["blocks"]) == t["replay"]
    if r >= 10:
        domain = read(REPORTS / f"training/domains-{r:04}.json")
        assert domain["round"] == r and domain["teacher_windows_checked"] == t["unique"]
    return previous


def verify_eval(r, row, episodes, spec, record):
    sha = row["sha256"]
    assert re.fullmatch("[a-f0-9]{64}", sha)
    name = f"evaluation/eval-physical-{r:04}.json"
    report = read(REPORTS / name)
    validate(report, r, sha)
    assert report["source_round"] == (r or 82)
    if r:
        assert report["source_run"] == (record["parent"]["run"] if r <= 9 else record["run"])
    else:
        assert report["source_sha256"] == record["source"]["source_sha256"]
    assert report["episodes"] == len(episodes) == int(row["episodes"]) == 11
    assert report["total"] == int(row["total"])
    expected = {(task, k) for task, ids in CASES.items() for k in ids}
    assert {(e["task"], int(e["case"])) for e in episodes} == expected
    for e in episodes:
        assert e["sha256"] == sha and e["reason"] != "wrapper_rejected"
        assert int(e["success"]) == int(e["reason"] == "success")
        assert 0 < int(e["steps"]) <= int(e["limit"]) == LIMIT[e["task"]]
    scores = []
    for task, ids in CASES.items():
        hits = sum(int(e["success"]) for e in episodes if e["task"] == task)
        assert hits == int(row[task]) == report["by_task"][task]["success"]
        scores.append(f"{hits}/{len(ids)}")
    line = f"](reports/{name}) | " + " | ".join(scores) + f" | **{report['total']}/11** |"
    assert spec.count(line) == 1, r


def verify_coverage(r):
    path = REPORTS / "coverage"
    summary = read(path / f"physical-coverage-{r:04}.json")
    assert summary["protocol"] == CONFIG["protocol"] and summary["sim_commit"] == SIM_REV
    assert summary["round"] == r and summary["blocks"] == 5
    assert set(map(int, summary["delays"])) == set(range(5))
    joints = ("shoulder pan", "shoulder lift", "elbow", "wrist flex", "wrist roll")
    expected = set(itertools.product(CASES, ("bias", "tracking", "change"), joints))
    for name, actor in (("parent", r - 1), ("trained", r)):
        ref = summary["references"][name]
        assert ref["actor"] == actor and ref["csv"] == f"physical-coverage-{r:04}-{name}.csv"
        measurements = rows(path / ref["csv"])
        assert len(measurements) == 45
        assert {(m["task"], m["metric"], m["joint"]) for m in measurements} == expected
        counts = ref["counts"]
        for metric in ("stress_ratio", "pooled_ratio", "max_condition_ratio"):
            values = [float(m[metric]) for m in measurements]
            for key, threshold in (("covered", 1), ("twice", 2)):
                assert counts[metric][key] == sum(x >= threshold for x in values), (r, name, metric)
            assert counts[metric]["smallest"] == min(values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Verify the original round-0016.pt without loading it")
    parser.add_argument("--variants", action="store_true", help="Apply and check all collection patches using Git")
    args = parser.parse_args()
    record = read(HERE / "provenance/canonical.json")
    source_checks(record)
    if args.variants:
        with tempfile.TemporaryDirectory() as tmp:
            for name in VARIANTS:
                materialize(Path(tmp), name)
        print("Applied and verified all five historical code variants.")
    spec = (HERE / "spec.md").read_text()
    rounds = rows(REPORTS / "rounds.csv")
    episodes = rows(REPORTS / "episodes.csv")
    assert len(rounds) == 60 and len(episodes) == 660
    assert len(list((REPORTS / "evaluation").glob("eval-physical-*.json"))) == 60
    assert CONFIG["sim_commit"] == SIM_REV
    verify_relabel(record, rounds[9]["sha256"])
    updates = 0
    for r, row in enumerate(rounds):
        assert int(row["round"]) == r
        updates = verify_training(r, row, updates, record)
        verify_eval(r, row, [e for e in episodes if int(e["round"]) == r], spec, record)
        if r >= 10:
            verify_coverage(r)
    assert [r for r, row in enumerate(rounds) if int(row["total"]) == 11] == [16, 48]
    assert updates == 100757 and int(rounds[16]["updates"]) == 17835
    assert rounds[16]["sha256"] == MODEL_SHA
    print("Verified 60 evaluations, 660 episode rows, 59 training budgets, round 10 relabeling and 50 coverage reports.")
    if args.checkpoint:
        if digest(args.checkpoint) != MODEL_SHA:
            raise SystemExit("Checkpoint does not match the published round 16.")
        print("Verified round 16 SHA-256", MODEL_SHA)


if __name__ == "__main__":
    main()
