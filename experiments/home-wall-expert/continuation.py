"""Evidence-driven recovery experiments, kept separate from whole-run scoring.

Re-execute the real physical prefix. A new controller sees no future noise
and no state from the previous expert. Optional alternate command innovations
are specified before reset and preserve all history up to the takeover.
"""

import argparse
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from assessment import Audit
from environment import WallCopyTask
from evidence import Recorder, compare_contacts, dumps, play_prefix, sha256, verify
from expert import VERSION
from params import EpisodeParams
from scoring import Tolerance
from telemetry import Rollout


def prefix(z, when, alternative=None):
    info = json.loads(str(z["description"]))
    p = EpisodeParams.loads(str(z["params"]))
    details = info["extra"]
    commands = z["controls"]
    if when < 0 or when >= len(commands):
        raise ValueError("handoff is outside the live episode")
    if info.get("motor_tail") is not None:
        raise ValueError("use a single unbranched source trace")
    if any(u[0] >= when for u in details.get("pulses", [])) or any(
        u[1] is None or u[1] > when for u in details.get("locks", [])
    ):
        raise ValueError("an intervention is still pending")
    rec = Recorder(poses=True)
    tail = (when, alternative) if alternative is not None else None
    w = WallCopyTask(
        p, noise_seed=info["noise_seed"], motor_tail=tail, tol=Tolerance(**info["tol"]), recorder=rec
    )
    play_prefix(w, rec, commands, details, when)
    if w.done:
        raise RuntimeError("terminal prefix")
    np.testing.assert_array_equal(rec.c[:when], commands[:when])
    np.testing.assert_array_equal(rec.t[: when * 8], z["ticks"][: when * 8])
    if "poses" in z:
        rec.snapshot(w, when)
        np.testing.assert_array_equal(rec.body_poses[: when + 1], z["poses"][: when + 1])
        np.testing.assert_array_equal(rec.arm[: when + 1], z["q"][: when + 1])
    if "lateral_contacts" in z:
        s = z["lateral_contacts"]
        got = np.asarray(rec.lateral, dtype=s.dtype)
        compare_contacts(got, s[s["tick"] <= when * 8])
    if w.state().pending():
        np.testing.assert_array_equal(w.state().pending(), list(w.motor.queue))
    return w, rec, info


def run(job):
    idx, source, folder, when, alternative, limit = job
    with np.load(source, allow_pickle=False) as z:
        w, r, info = prefix(z, when, alternative)
    pre = w.state()
    meta = dict(
        info["extra"],
        handoff=when,
        version=VERSION,
        origin=sha256(source),
        intervention="none after handoff",
    )
    a = Rollout(verify_calls=True)
    audit = Audit()
    first = None
    while not w.done:
        if limit and w.i - when >= limit:
            w.stop = "comparison limit"
            break
        v = w.state()
        u = a.act(v)
        if a.stop:
            w.stop = a.stop
            break
        if first is None:
            first = [*u.arm, bool(u.close)]
        audit.observe(v, a, u)
        r.phase = a.phase
        r.cell = a.cell
        r.body = a.i
        a.mark_issued(v.i, u)
        w.step(u, expert=True)
    meta["slides"] = a.slides
    meta["contact_repairs"] = a.seat_proofs
    proof = verify(r.data(w, meta))
    filename = f"{idx:04d}.npz"
    digest = r.save(folder / filename, w, meta)
    return dict(
        idx=idx,
        version=VERSION,
        at=when,
        alternative=alternative,
        trace=filename,
        sha256=digest,
        source_sha=meta["origin"],
        original=info["end"],
        loaded=pre.e.grip,
        prior_dwell=int(r.t[when * 8 - 1]["dwell"]) if when else 0,
        prefix_ticks=when * 8,
        remaining=pre.remaining,
        first=first,
        queries=a.query_summary(),
        entry=audit.first,
        end=w.score.end or w.stop,
        ticks=w.score.ticks,
        events=a.events,
        contact_repairs=a.seat_proofs,
        issues=audit.issues,
        final=w.score.g.inspect(w.e, w.score.grasped).issues,
        proof=proof,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("file", type=Path)
    p.add_argument("--at", type=int, required=True)
    p.add_argument("--innovations", default="")
    p.add_argument("--limit", type=int)
    p.add_argument("-j", type=int, default=3)
    args = p.parse_args()
    folder = Path(os.environ["WALL_RUN"]) / "continuations" / args.name
    folder.mkdir(parents=True, exist_ok=False)
    alternatives = [None] + [int(k) for k in args.innovations.split(",") if k]
    if len(set(alternatives)) != len(alternatives):
        raise ValueError("duplicate suffix")
    (folder / "plan.json").write_text(
        dumps(
            dict(
                source=sha256(args.file),
                at=args.at,
                version=VERSION,
                alternatives=alternatives,
                limit=args.limit,
                source_code={p.name: sha256(p) for p in Path(".").glob("*.py")},
            )
        )
    )
    jobs = [(i, args.file, folder, args.at, seed, args.limit) for i, seed in enumerate(alternatives)]
    first = []
    with (
        (folder / "results.jsonl").open("x") as out,
        ProcessPoolExecutor(
            max_workers=min(args.j, len(jobs)), mp_context=mp.get_context("spawn")
        ) as pool,
    ):
        for record in pool.map(run, jobs):
            out.write(dumps(record) + "\n")
            out.flush()
            first.append(record["first"])
            if first[-1] != first[0]:
                raise RuntimeError("new private innovations changed first action")
            print(record["idx"], record["end"], record["ticks"], record["issues"])
    print("Verified identical prefix and initial response across", len(jobs), "continuations.")


if __name__ == "__main__":
    main()
