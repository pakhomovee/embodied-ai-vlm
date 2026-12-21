"""Aggregate exact matched render pairs, with full-frame and local image discrepancies."""

import json
from collections import defaultdict

import numpy as np

from scripts.report_walkthroughs import rows
from scripts.verify_sensor_render import OUT


def report(profile):
    scores = defaultdict(list)
    for task in ("lift", "stack", "sort"):
        prior, current = [
            rows(OUT / profile / mode / f"{task}.csv")
            for mode in ("original", "current")
        ]
        for old, new in zip(prior, current, strict=True):
            keys = ("task", "episode", "frame", "view")
            if any(old[k] != new[k] for k in keys):
                raise ValueError("Mismatched sensor pair")
            pair = np.array(
                [
                    [float(r[k]) for k in ("mae", "column90", "edge_mae")]
                    for r in (old, new)
                ]
            )
            for group in (
                "all",
                "top" if new["view"] == "front" else "wrists",
                task + "/" + new["view"],
            ):
                scores[group].append(pair)
    if len(scores["all"]) != 1120:
        raise ValueError("Incomplete reserved replay")
    result = {}
    for group, values in scores.items():
        a = np.array(values)
        result[group] = {
            "pairs": len(a),
            "improved": int(np.sum(a[:, 1, 0] < a[:, 0, 0])),
            **dict(
                zip(
                    ("mae", "column90", "edge_mae"),
                    a.mean(0).T.round(3).tolist(),
                    strict=True,
                )
            ),
        }
    return result


if __name__ == "__main__":
    dest = OUT / "station_8490" / "summary.json"
    dest.write_text(json.dumps(report("station_8490"), indent=2) + "\n")
