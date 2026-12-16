"""Summarize paired Sort stress tests. Each unit is a recording, not an independent trial."""
import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np


def read_grid(folder, profiles):
    grid = {}
    for file in sorted(folder.glob("sort-*.csv")):
        with file.open() as stream:
            for row in csv.DictReader(stream):
                key = (int(row["episode"]), row["profile"], float(row["dx_mm"]), float(row["dy_mm"]))
                if key in grid:
                    raise ValueError(f"Duplicate case {key}")
                grid[key] = row
    ids = sorted({key[0] for key in grid})
    if not ids:
        raise ValueError(f"No records in {folder}")
    expected = {(0., 0.)}
    for size in (0.5, 1., 2.):
        expected.update([(size, 0), (-size, 0), (0, size), (0, -size)])
    if set(grid) != {(i, p, x, y) for i in ids for p in profiles for x, y in expected}:
        raise ValueError("Missing or unexpected perturbations")
    return ids, grid


def verdict(row):
    """Describe the observation at termination. A placement may also miss dwell."""
    if int(row["success"]):
        return "pass"
    if int(row["green_placed"]):
        return "other"
    if not int(row["held_frames"]):
        return "no grip"
    if float(row["peak_mm"]) <= 5:
        return "low"
    return "outside" if not int(row["green_inside"]) else "unsettled"


def write_table(file, rows):
    with file.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(ids, grid, profile, radius):
    directions = [(0., 0.)] if not radius else [(-radius, 0), (radius, 0), (0, -radius), (0, radius)]
    rows = [grid[i, profile, x, y] for i in ids for x, y in directions]
    passed = np.array([int(r["success"]) for r in rows]).reshape(len(ids), -1)
    nominal = np.array([int(grid[i, profile, 0, 0]["success"]) for i in ids])
    held = np.array([int(r["held_frames"]) > 0 for r in rows])
    lifted = np.array([float(r["peak_mm"]) > 5 for r in rows])
    return dict(profile=profile, radius_mm=radius, trials=passed.size, successes=int(passed.sum()),
                all_directions=int(passed.all(1).sum()), any_direction=int(passed.any(1).sum()),
                lost_nominal=int((nominal[:, None] > passed).sum()),
                gained_over_nominal=int((nominal[:, None] < passed).sum()),
                opposing_grip=int(held.sum()), lifted_over_5mm=int(lifted.sum()),
                green_placed=sum(int(r["green_placed"]) for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    profiles = ["original", "refit"]
    ids, grid = read_grid(args.folder, profiles)
    rows = [dict(**row, result=verdict(row)) for row in grid.values()]
    write_table(args.folder / "trials.csv", rows)
    stats = [summarize(ids, grid, p, d) for p in profiles for d in (0, .5, 1., 2.)]
    write_table(args.folder / "summary.csv", stats)
    episodes = []
    for i in ids:
        entry = dict(episode=i, split="reserved" if i % 5 == 3 else "fit")
        for p in profiles:
            entry[p + "_nominal"] = int(grid[i, p, 0, 0]["success"])
            group = [r for (j, tag, x, y), r in grid.items() if j == i and p == tag and (x or y)]
            entry[p + "_passes"] = sum(int(r["success"]) for r in group)
            entry[p + "_grips"] = sum(int(r["held_frames"]) > 0 for r in group)
            entry[p + "_lifts"] = sum(float(r["peak_mm"]) > 5 for r in group)
        episodes.append(entry)
    write_table(args.folder / "episodes.csv", episodes)
    for p in profiles:
        scores = [e[p + "_passes"] for e in episodes]
        print(p, "shifted passes", sum(scores), "of", 12 * len(ids),
              "pass all 13", sum(e[p + "_nominal"] and e[p + "_passes"] == 12 for e in episodes),
              "vary across shifts", sum(0 < x < 12 for x in scores))
        print(Counter(r["result"] for r in rows if r["profile"] == p and float(r["radius_mm"])))
    differences = np.array([e["refit_passes"] - e["original_passes"] for e in episodes]) / 12
    bootstrap = np.random.default_rng(42).choice(differences, (10000, len(ids))).mean(1)
    print("Paired change in percentage points, 95% episode bootstrap interval",
          np.round(100 * np.r_[differences.mean(), np.percentile(bootstrap, [2.5, 97.5])], 2))


if __name__ == "__main__":
    main()
