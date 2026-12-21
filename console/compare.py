"""Validate the paired closed-loop grid and report outcomes without simulator dependencies."""

import json
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "experiments/records"
TASKS = {"lift": 300, "stack": 390, "sort": 1350}
POLICIES = ("MT-01", "MT-06")
SEEDS = range(9000000, 9000005)
GEOMETRIES = ("ta", "ta_fixed", "movable", "ta_refined")


def geometries(task):
    return GEOMETRIES[:-1] if task == "lift" else GEOMETRIES


def read():
    trials = {}
    for filename in (
        "ta-closed-loop.jsonl",
        "ta-closed-loop-refined.jsonl",
        "ta-closed-loop-control.jsonl",
    ):
        if not (RECORDS / filename).exists():
            continue
        for line in (RECORDS / filename).read_text().splitlines():
            r = json.loads(line)
            t, _g, _p, _a, _s = key = tuple(
                r[k] for k in ("task", "geometry", "policy", "adapter", "seed")
            )
            if key in trials:
                raise ValueError(f"Duplicate {key}")
            if (
                r["reason"] not in ("success", "timeout", "fall")
                or not 1 <= r["steps"] <= TASKS[t]
            ):
                raise ValueError(key)
            if r["reason"] == "timeout" and r["steps"] != TASKS[t]:
                raise ValueError(f"Short timeout {key}")
            if len(r["initial"]) != (2 if t == "sort" else 1):
                raise ValueError(key)
            trials[key] = r
    return trials


def check(trials):
    expected = {
        (t, g, p, a, s)
        for t in TASKS
        for g in (*geometries(t), "track1")
        for p, a, s in product(POLICIES, "ABC", SEEDS)
    }
    if set(trials) - expected or any(k[0] != "sort" for k in expected - set(trials)):
        raise ValueError(
            f"{len(expected - trials.keys())} missing and {len(trials.keys() - expected)} extra trials"
        )
    for (t, g, p, a, s), r in trials.items():
        ref = trials[t, g, POLICIES[0], "A", s]
        if ref["spawn"] != r["spawn"]:
            raise ValueError(f"Unpaired objects {(t, g, p, a, s)}")
        if any(
            abs(x - y) > 0.001
            for xs, ys in zip(ref["initial"], r["initial"], strict=True)
            for x, y in zip(xs, ys, strict=True)
        ):
            raise ValueError(f"Unpaired state {(t, g, p, a, s)}")


def rate(rows):
    if not rows:
        return "—"
    n = sum(r["reason"] == "success" for r in rows)
    return f"{n}/{len(rows)} ({100 * n / len(rows):.0f}%)"


def report(trials):
    check(trials)
    lines = []
    for t in TASKS:
        lines.extend(
            [
                f"### {t.title()}",
                "",
                "| Geometry | Policy | A | B | C |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for g in (*geometries(t), "Pooled", "track1"):
            for p in POLICIES:
                cells = [g, p]
                for a in "ABC":
                    rows = [
                        trials[t, k, p, a, s]
                        for k in (geometries(t) if g == "Pooled" else [g])
                        for s in SEEDS
                        if (t, k, p, a, s) in trials
                    ]
                    cells.append(rate(rows))
                lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(
        [
            "### Changes on the same scenes",
            "",
            "Each pair is wins / losses against A. A win means the correction turned a failure into success. A loss means the reverse. All other outcomes tied. The final columns count episodes with a recorded grasp at a control tick. Sort requires both arms to have registered a grasp at some point for this diagnostic.",
            "",
            "| Task | Policy | B vs A | C vs A | Grasps A | Grasps B | Grasps C |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for t, p in product(TASKS, POLICIES):
        paired = [
            [trials[t, g, p, a, s] for a in "ABC"]
            for g, s in product(geometries(t), SEEDS)
            if all((t, g, p, a, s) in trials for a in "ABC")
        ]
        cells = [t, p]
        for j in (1, 2):
            diffs = [
                int(pair[j]["reason"] == "success")
                - int(pair[0]["reason"] == "success")
                for pair in paired
            ]
            cells.append(f"{diffs.count(1)} / {diffs.count(-1)}")
        cells.extend(
            f"{sum(all(pair[j]['grasps']) for pair in paired)}/{len(paired)}"
            for j in range(3)
        )
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(report(read()))
