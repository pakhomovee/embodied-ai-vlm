"""Summarize paired approach windows against fixed TA wrist frames."""
import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.report_ta_robustness import write_table


def summarize(rows, episode):
    paired = {}
    for r in rows:
        key = (int(r["relative"]), r["model"])
        if int(r["episode"]) != episode or key in paired:
            raise ValueError(f"Incorrect or duplicate trace record in {episode}")
        paired[key] = r
    models = ("baseline", "patch")
    times = sorted({t for t, _ in paired})
    if not times or times != list(range(times[0], 1)) or len(paired) != len(times)*2:
        raise ValueError(f"Unpaired window in {episode}")
    samples = []
    for t in times:
        a, b = [paired[t, m] for m in models]
        if (a["frame"], a["real_pixels"]) != (b["frame"], b["real_pixels"]):
            raise ValueError(f"Unmatched TA reference at {episode} {t}")
        if a["real_pixels"] != "":
            samples.append(t)
    visible = [t for t in samples if int(paired[t, "baseline"]["real_pixels"]) > 0]
    entry = dict(episode=episode, split="reserved" if episode % 5 == 3 else "fit",
                 samples=len(samples), visible=len(visible))
    for model in models:
        track = [paired[t, model] for t in times]
        metrics = {}
        for field in ("tilt_deg", "step_deg", "travel_mm"):
            metrics[field] = max(float(r[field]) for r in track)
        metrics["mismatch"] = sum((int(paired[t, model]["real_pixels"]) > 0) !=
                                  (int(paired[t, model]["sim_pixels"]) > 0) for t in samples)
        for label, offsets in (("iou", visible), ("close_iou", [t for t in visible if t >= -15])):
            values = [float(paired[t, model]["iou"]) for t in offsets]
            if not np.all(np.isfinite(values)):
                raise ValueError(f"Missing visible score at {episode}")
            metrics[label] = np.mean(values) if values else np.nan
        entry.update({model + "_" + k: round(float(v), 6) for k, v in metrics.items()})
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    records = []
    for file in sorted(args.folder.glob("sort-*.csv")):
        with file.open() as stream:
            records.append(summarize(csv.DictReader(stream), int(file.stem.split("-")[1])))
    # Sort 29 ends before there is a green jaw interval.
    if [r["episode"] for r in records] != [i for i in range(100) if i != 29]:
        raise ValueError("Expected 99 Sort episodes with recorded left closure")
    write_table(args.folder / "rotation.csv", records)
    for group in ("all", "reserved"):
        rows = [r for r in records if group == "all" or r["split"] == group]
        print(group, len(rows), "sampled", sum(r["samples"] for r in rows),
              "visible", sum(r["visible"] for r in rows))
        for key in ("tilt_deg", "step_deg", "travel_mm", "iou", "close_iou", "mismatch"):
            a, b = [np.array([r[m+"_"+key] for r in rows]) for m in ("baseline", "patch")]
            if key == "mismatch":
                print(key, a.sum(), b.sum())
            elif "iou" in key:
                print(key, np.isfinite(a).sum(), np.nanmean(a), np.nanmean(b))
                delta = (b-a)[np.isfinite(a)]
                boot = np.random.default_rng(42).choice(delta, (10000, len(delta))).mean(1)
                print("episode bootstrap", np.percentile(boot, [2.5, 97.5]))
            else:
                print(key, *[np.percentile(v, [50, 90, 100]).round(3) for v in (a, b)])
                if key == "tilt_deg":
                    for v in (a, b):
                        print("over 45 degrees", [r["episode"] for r, x in zip(rows, v) if x > 45])


if __name__ == "__main__":
    main()
