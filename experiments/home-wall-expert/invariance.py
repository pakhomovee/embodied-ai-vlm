"""Check DAgger query independence and exact live continuation at 30 Hz.

Only this test harness owns the reference trajectory, seeds and score. A
restored expert gets only the State at the selected decision boundary.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
from collections import Counter
from pathlib import Path

import numpy as np

from assessment import Audit
from continuation import prefix
from environment import WallCopyTask, WallEnvConfig
from evidence import Recorder, compare_contacts, dumps, sha256, verify
from expert import VERSION, Expert
from query_check import assert_same, fingerprint
from supervision import label_only
from telemetry import Rollout


def compare(a, b, keys=("controls", "ticks", "q", "poses", "final_interval")):
    for key in keys:
        if key not in a and key not in b:
            continue
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    compare_contacts(a["lateral_contacts"], b["lateral_contacts"])
    for key in ("end", "clock", "gate", "best", "first"):
        assert json.loads(str(a["description"]))[key] == json.loads(str(b["description"]))[key], key


def execute(w, rec, *, fresh=False, duals=False, unrelated=None, extra=None):
    actor = Expert()
    audit = Audit()
    log = Rollout()
    phases = Counter()
    n = twice = ordered = 0
    while not w.done:
        v = w.state()
        at = v.i
        if fresh:
            actor = Expert()
        if duals:
            before = fingerprint(v)
        out = actor.decide(v)
        if duals:
            # The queried state contains only independent physical evidence.
            # Also re-query after a state from another rollout.
            assert_same(out, Expert().decide(v), at)
            twice += 1
            if n % 67 == 0 or out.phase != log.phase:
                if unrelated is not None:
                    actor.decide(unrelated)
                copy = pickle.loads(pickle.dumps(v, protocol=5))
                assert_same(out, actor.decide(copy), at)
                label = label_only(copy)
                if out.stop:
                    assert label is None
                else:
                    assert label is not None and not label.arm.flags.writeable
                    assert label.close == out.action.close
                    np.testing.assert_array_equal(label.arm, out.action.arm)
                ordered += 1
            if fingerprint(v) != before or w.i != at:
                raise AssertionError(f"mutating decision at {at}")
        phases[out.phase] += 1
        if out.stop:
            w.stop = out.stop
            break
        log.observe(v, out)
        audit.observe(v, log, out.action)
        rec.phase, rec.body, rec.cell = out.phase, out.body, out.cell
        w.step(out.action, expert=True)
        n += 1
    data = rec.data(w, extra)
    return data, dict(
        controls=n,
        phase_counts=dict(phases),
        decision_pairs=twice,
        interleaved=ordered,
        issues=audit.issues,
        checks=len(log.audit),
        releases=audit.releases,
        end=w.stop or w.score.end,
    )


def check(source, at, fresh=True):
    with np.load(source, allow_pickle=False) as saved:
        info = json.loads(str(saved["description"]))
        if at < (info["extra"].get("handoff") or 0):
            raise ValueError("branch precedes the end of the fixture")
        # prefix reconstructs the simulator with issued actions only. No
        # teacher calls occur during restoration. Compare only after acting.
        w, rec, _ = prefix(saved, at)
        if info["extra"].get("version", VERSION) != VERSION:
            raise ValueError("teacher differs from the recorded source")
        data, result = execute(w, rec, fresh=fresh, extra=info["extra"])
        compare(saved, data)
        return dict(
            control=at,
            phase=saved["controls"]["phase"][at].decode(),
            remaining_commands=result["controls"],
            remaining_ticks=len(data["ticks"]) - at * 8,
            end=result["end"],
            recreate_every_step=fresh,
        )


def run(label, seed, tier, shape, cuts):
    target = Path(os.environ["WALL_RUN"]) / "stateless" / label
    target.mkdir(parents=True, exist_ok=False)
    meta = dict(
        version=VERSION,
        seed=seed,
        tier=tier,
        shape=shape,
        source={f.name: sha256(f) for f in Path(".").glob("*.py")},
    )
    (target / "plan.json").write_text(dumps(meta))
    outsider = WallCopyTask(WallEnvConfig(seed + 30277, "strong", (1, 1)))
    other = outsider.state()
    rec = Recorder(poses=True)
    w = WallCopyTask(WallEnvConfig(seed, tier, shape), read_back=True, recorder=rec)
    source = target / "uninterrupted.npz"
    data, report = execute(w, rec, duals=True, unrelated=other, extra=meta)
    report.update(record=verify(data), sha256=rec.save(source, w, meta))
    (target / "baseline.json").write_text(dumps(report) + "\n")
    print("baseline", dumps(report))
    stages = data["controls"]["phase"]
    results = []
    for cut in cuts:
        if cut.isdigit():
            at = int(cut)
        else:
            indices = np.flatnonzero(stages == cut.encode())
            if not indices.size:
                raise ValueError("requested phase absent: " + cut)
            at = int(indices[len(indices) // 2])
        result = check(source, at)
        results.append(result)
        print("exact", dumps(result))
        (target / "verified.json").write_text(dumps(dict(episode=report, restores=results)) + "\n")
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--seed", type=int, default=82000)
    cli.add_argument("--tier", default="strong")
    cli.add_argument("--shape")
    cli.add_argument("--cuts", default="0,1,carry,release,finish")
    a = cli.parse_args()
    run(a.name, a.seed, a.tier, tuple(map(int, a.shape)) if a.shape else None, a.cuts.split(","))
