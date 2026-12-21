"""Pack within-episode near-equality flags as a sensitivity profile only."""

import csv
from collections import defaultdict

import numpy as np

from scripts.demo_frame_reuse import OUT, ROOT


def export():
    rows = defaultdict(list)
    with (OUT / "pairs.csv").open() as f:
        for r in csv.DictReader(f):
            series = rows[r["task"], int(r["episode"]), r["view"]]
            assert int(r["second_frame"]) == len(series) + 1
            series.append(int(r["sum_abs_rgb"]) <= 92160)  # 0.1 per RGB channel
    arrays = {}
    for task in ("lift", "stack", "sort"):
        views = (
            ("front", "left_wrist", "right_wrist")
            if task == "sort"
            else ("front", "wrist")
        )
        episodes = [
            np.column_stack([rows[task, ep, v] for v in views])
            for ep in range(50 if task == "lift" else 100)
        ]
        arrays[task] = np.concatenate(episodes)
        arrays[task + "_lengths"] = np.array([len(ep) for ep in episodes])
    np.savez_compressed(ROOT / "src/so101/simulator/demo_holds.npz", **arrays)


if __name__ == "__main__":
    export()
