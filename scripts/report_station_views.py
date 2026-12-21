"""Summarize synchronized reserved camera pairs, keeping failed detections visible."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from scripts.reconstruct_station import ROOT
from scripts.report_walkthroughs import metric_key, rows, stats, xy


def compare_stream(group, events):
    pixel_errors, pickup, scales, edges = [], [], [], []
    missing = both_missing = attempted = 0
    for row in group:
        task, ep, t, camera = metric_key(row)
        side = "left" if camera == "left_wrist" else "right"
        event = events[task, ep, side]
        if camera != "front" and event["object_color"] == "green" and side == "right":
            # The existing Stack wrist detector only tracks red.
            continue
        attempted += 1
        color = "green" if side == "left" else "red"
        real, sim = [xy(row, color, name) for name in ("real", "sim")]
        visible = [np.isfinite(pt).all() for pt in (real, sim)]
        if camera == "left_wrist" and t == 0:
            for y in (390, 410, 430, 450):
                edges.append(
                    abs(float(row[f"real_edge{y}"]) - float(row[f"sim_edge{y}"]))
                )
        if not all(visible):
            missing += int(any(visible))
            both_missing += int(not any(visible))
            continue
        distance = np.linalg.norm(sim - real)
        pixel_errors.append(distance)
        scales.append(
            np.sqrt(float(row[f"{color}_sim_area"]) / float(row[f"{color}_real_area"]))
        )
        if event["jaw_start"] and t == int(event["jaw_start"]) + 2:
            pickup.append(distance)
    return {
        "pairs": len(group),
        "eligible": attempted,
        "one_detection": missing,
        "neither": both_missing,
        "center_px": stats(pixel_errors),
        "pickup_px": stats(pickup),
        "apparent_scale": stats(scales),
        "reset_edges_px": stats(edges),
        "sharpness_ratio": np.median([float(r["sharp_sim"]) for r in group])
        / np.median([float(r["sharp_real"]) for r in group]),
        "mae80": np.mean([float(r["mae80"]) for r in group]),
    }


def report(path):
    events = {
        (r["task"], int(r["episode"]), r["side"]): r
        for r in rows(ROOT / "experiments/records/ta-jaw-events.csv")
    }
    groups = defaultdict(list)
    metrics = rows(path)
    if len(set(map(metric_key, metrics))) != 5550 or len(metrics) != 5550:
        raise ValueError("Expected 5,550 unique synchronized camera pairs")
    for row in metrics:
        if row["split"] != "reserved":
            continue
        task, ep, _, camera = metric_key(row)
        if task == "sort":
            task += "_A" if ep < 49 else "_B"
        groups[task + "/" + camera].append(row)
    result = {key: compare_stream(group, events) for key, group in groups.items()}
    tape = rows(path.with_name("final-tape.csv"))
    if len(tape) != 600:
        raise ValueError("Expected 600 tape scanlines")
    for category in ("outer", "interior"):
        valid = [r for r in tape if r["category"] == category and r["center_error_px"]]
        result[category] = {
            key: stats([float(r[key]) for r in valid])
            for key in ("center_error_px", "width_error_px")
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    args = parser.parse_args()
    args.metrics.with_name("view-summary.json").write_text(
        json.dumps(report(args.metrics), indent=2, allow_nan=False) + "\n"
    )
