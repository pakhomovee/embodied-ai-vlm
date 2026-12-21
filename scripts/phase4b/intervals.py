"""One-to-one temporal comparisons. Unmatched candidates and simulation-only events are retained."""

import json
from collections import defaultdict

import numpy as np

from scripts.phase4.benchmark import split, summary

from .measure import dump
from .report import records
from .track import OUT


def pair(ref, sim):
    # Ordered alignment maximizes the number of near matches, breaking ties by time error.
    n, m = len(ref), len(sim)
    cost = np.zeros((n + 1, m + 1))
    path = np.zeros_like(cost, dtype=int)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            t = sim[j - 1]["start"]
            a = ref[i - 1]
            d = max(a["lower"] - t, 0, t - a["upper"])
            options = [
                cost[i - 1, j],
                cost[i, j - 1],
                cost[i - 1, j - 1] + (100 * (n + m) - d if d <= 15 else -1),
            ]
            path[i, j] = np.argmax(options)
            cost[i, j] = max(options)
    out = []
    while n or m:
        step = 0 if not m else 1 if not n else path[n, m]
        out.append(
            (ref[n - 1] if step != 1 else None, sim[m - 1] if step != 0 else None)
        )
        n -= step != 1
        m -= step != 0
    return out[::-1]


def main():
    groups = defaultdict(lambda: defaultdict(list))
    for mode, name in [("base", "interaction_events"), ("trial", "trial_events")]:
        for v in records(name):
            if v["event"] in ["visual_carry_cue", "jaw_closure"]:
                continue
            groups[tuple(v[k] for k in ("task", "episode", "side", "role", "event"))][
                "real" if v["source"] == "estimated" else mode
            ].append(v)
    output = []
    for (task, e, side, role, event), group in groups.items():
        for mode in ["base", "trial"]:
            for x, y in pair(group["real"], group[mode]):
                delta = None
                if x and y:
                    delta = y["start"] - min(x["upper"], max(y["start"], x["lower"]))
                output.append(
                    {
                        "task": task,
                        "episode": e,
                        "side": side,
                        "role": role,
                        "event": event,
                        "mode": mode,
                        "split": split(e),
                        "lower": x["lower"] if x else None,
                        "upper": x["upper"] if x else None,
                        "sim_frame": y["start"] if y else None,
                        "delta": delta,
                        "censored": x["censored"] if x else None,
                        "status": "matched" if x and y else "miss" if x else "extra",
                    }
                )
    dump("event_alignment", output)
    stats = {}
    for side in ["left", "right"]:
        for event in [
            "first_contact",
            "pre_grasp_displacement",
            "grasp",
            "liftoff",
            "slip",
            "release",
            "drop",
            "impact",
            "settling",
        ]:
            for mode in ["base", "trial"]:
                a = [
                    d
                    for d in output
                    if d["task"] == "sort"
                    and d["side"] == side
                    and d["role"] == ("green" if side == "left" else "red")
                    and d["event"] == event
                    and d["mode"] == mode
                ]
                measured = [x for x in a if x["lower"] is not None]
                errors = [abs(x["delta"]) for x in measured if x["delta"] is not None]
                stats[f"{side}-{mode}-{event}"] = {
                    "estimated": len(measured),
                    "extra": len(a) - len(measured),
                    "miss": len(measured) - len(errors),
                    "within_three": sum(t <= 3 for t in errors),
                    "error": summary(errors),
                }
    (OUT / "timing.json").write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
