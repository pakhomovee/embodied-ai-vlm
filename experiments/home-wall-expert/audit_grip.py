"""Audit local reacquisition after an imperfect delivery using the raw trace.

This operation is a new closed-jaw grasp. It is not scored as a pad push.
Check all quiet samples, commanded arm targets, both jaw loads, support
drift, progress at the next inspection and final completion independently.
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from evidence import dumps, sha256
from params import EpisodeParams
from scoring import TABLE


def quiet_interval(ticks, before, bodies, duration):
    b = before * 8
    if b < duration:
        return False
    mask = sum(1 << int(j) for j in set(bodies) if j >= 0)
    window = ticks[b - duration : b]
    return bool(
        mask
        and len(window) == duration
        and np.all((window["quiet"] & mask) == mask)
        and not np.any(window["hit"] & mask)
    )


def physical_grip(ticks, controls, a, b, i):
    """Validate a constant issued arm target before a fresh opposed grip."""
    if not 0 < a < b <= len(controls) or 8 * b > len(ticks):
        return False, False
    u = controls[a:b]
    stationary = bool(np.all(u["close"]) and np.max(abs(u["issue"] - controls[a - 1]["issue"])) < 1e-6)
    t = ticks[8 * a : 8 * b]
    late = t[-8:]
    grip = bool(np.all(late["grip"] == i) and np.all(late["opposed"] > 0))
    return stationary, grip


def inspect(z, row):
    p = EpisodeParams.loads(str(z["params"]))
    ticks, controls = z["ticks"], z["controls"]
    xyz = z["poses"][:, :8, :3].astype(float) * 1000
    checks = {c["t"]: c for c in row["checks"]}
    events = row["events"]
    duration = json.loads(str(z["description"]))["tol"]["settle"]
    for num, (a, _, kind, _, k, i) in enumerate(events):
        if kind != "repinch":
            continue
        before = checks.get(a)
        if not before or before["ids"][k] != i:
            raise ValueError("missing check before local grip")
        if a < 1 or controls[a - 1]["close"] or controls[a]["body"] != i:
            raise ValueError("unobserved opening or bad body")
        parent = TABLE if p.cells[k][1] == 0 else before["ids"][k - 1]
        quiet = quiet_interval(ticks, a, before["ids"], duration)
        supported = bool(parent >= 0 and ticks[8 * a - 1]["on"][i] & (1 << parent))
        following = events[num + 1] if num + 1 < len(events) else None
        b = following[0] if following else len(controls)
        moved = bool(following and following[2] == "lower")
        stationary, gripped = physical_grip(ticks, controls, a, b, i)
        next_check = next((r for t, r in checks.items() if t > a), None)
        direct = bool(
            next_check
            and next_check["i"] == i
            and next_check["k"] == k
            and not any(
                ev[2] in ("recover", "stage", "approach", "transit", "unwedge")
                for ev in events[num + 1 :]
                if ev[0] < next_check["t"]
            )
        )
        end = next_check["t"] if direct else min(b, len(xyz) - 1)
        others = [j for j in before["ids"] if j >= 0 and j != i]
        drift = np.linalg.norm(xyz[a : end + 1, others] - xyz[a, others], axis=2)
        stationary_work = float(drift.max(initial=0))
        d0 = xyz[a, i] - p.sites()[k]
        d1 = xyz[end, i] - p.sites()[k]
        fixed = bool(
            direct
            and next_check["ids"][k] == i
            and not next_check["issue"][k]
            and next_check["count"] > before["count"]
        )
        evidence = quiet and supported and stationary and moved and gripped
        yield dict(
            idx=row["idx"],
            seed=row["case"]["seed"],
            tier=max(p.dynamics.sigma),
            wall_pass=row["passed"],
            i=i,
            k=k,
            start=a,
            close_end=b,
            stop=end,
            quiet=quiet,
            supported=supported,
            stationary=stationary,
            opposed=gripped,
            moved=moved,
            confirmed=evidence,
            direct=direct,
            fixed=fixed,
            confirmed_fix=evidence and fixed,
            grid_before=float(np.linalg.norm(d0[:2])),
            grid_after=float(np.linalg.norm(d1[:2])),
            displacement_mm=(d1 - d0).tolist(),
            max_other_drift_mm=stationary_work,
            pre=before["issue"],
            post=next_check["issue"] if direct else None,
        )


def review(folder):
    rows = [json.loads(v) for v in (folder / "results.jsonl").read_text().splitlines()]
    for row in sorted(rows, key=lambda r: r["idx"]):
        if not any(e[2] == "repinch" for e in row.get("events", [])):
            continue
        path = folder / row["trace"]
        if sha256(path) != row["sha256"]:
            raise ValueError("trace digest mismatch")
        with np.load(path, allow_pickle=False) as z:
            yield from inspect(z, row)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("panel")
    args = p.parse_args()
    folder = Path(os.environ["WALL_RUN"]) / "panel" / args.panel
    records = list(review(folder))
    (folder / "regrips.jsonl").write_text("".join(dumps(x) + "\n" for x in records))
    fields = (
        "quiet",
        "supported",
        "stationary",
        "opposed",
        "moved",
        "confirmed",
        "direct",
        "fixed",
        "confirmed_fix",
    )
    for tier in sorted({r["tier"] for r in records}):
        a = [r for r in records if r["tier"] == tier]
        print(
            tier,
            "episodes",
            len({r["idx"] for r in a}),
            "corrected and passed",
            len({r["idx"] for r in a if r["confirmed_fix"] and r["wall_pass"]}),
            "attempts",
            len(a),
            dict(Counter(key for key in fields for r in a if r[key])),
        )
        if any(r["moved"] and not r["confirmed"] for r in a):
            print(
                "check unverified captures", [r["idx"] for r in a if r["moved"] and not r["confirmed"]]
            )


if __name__ == "__main__":
    main()
