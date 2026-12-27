"""Grouped calibration and evaluation of the new home drive model, offline only."""

import argparse
import json

import cv2 as cv
import numpy as np

from so101.simulator.home_copy import ROOT, drive_features

from .home_copy_replay import BASELINE, OUT, TAKES, read, replay

GROUPS = {"red": ("2",), "green": ("3a", "3b"), "yellow": ("4",), "blue": ("5",)}
# Evaluation only. Top corners on 3x 70 px final-frame crops centered on
# rounded color centroids. Never supplied to the simulator or ridge fit.
FINAL_QUADS = {
    "2": [[33, 40], [148, 33], [156, 146], [40, 152]],
    "3a": [[49, 55], [161, 63], [152, 176], [39, 166]],
    "3b": [[40, 55], [150, 58], [147, 173], [35, 169]],
    "4": [[45, 42], [159, 48], [154, 161], [39, 157]],
    "5": [[69, 39], [177, 76], [135, 185], [27, 148]],
}


def final_yaw(label, meta):
    uv = (np.array(FINAL_QUADS[label], float) - 1) / 3
    uv += (
        np.array(
            {"2": (481, 161), "3a": (555, 542), "3b": (465, 468), "4": (568, 233), "5": (559, 548)}[
                label
            ]
        )
        - 35
    )
    xy = cv.perspectiveTransform(uv[None], np.linalg.inv(meta["table_xy_to_uv"]))[0]
    edges = np.roll(xy, -1, axis=0) - xy
    return float(np.degrees(np.angle(np.exp(4j * np.arctan2(edges[:, 1], edges[:, 0])).mean())) / 4)


def training_labels(group):
    return [label for label in TAKES if label not in GROUPS[group]]


def training_rows(sent, measured, states):
    # Approximate combined delay and settling, using only previous sends.
    index = np.searchsorted(sent[:, 0], measured[:, 0] - 0.1, side="right") - 1
    valid = index >= 0
    features = np.array([drive_features(q) for q in sent[:, 1:]])
    # Estimate sensor zero from steady grasps. Exclude free travel and transitions.
    blocked = valid & (measured[:, 6] - sent[index, 6] > 3)
    blocked &= (abs(np.gradient(measured[:, 6])) < 0.12) & (abs(np.gradient(states[:, 5])) < 0.12)
    degrees_per_pct = BASELINE["span_ticks"][5] * 360 / 4095 / 100
    gap = (states[blocked, 5] - measured[blocked, 6]) * degrees_per_pct
    return features[index[valid]], measured[valid, 2:6] - states[valid, 1:5], gap


def calibrate(rows, labels):
    xs, ys, gaps = zip(*(rows[l] for l in labels), strict=True)
    x, y = np.vstack(xs), np.vstack(ys)
    # Part of the gap can be pad compression. Limit the rigid correction to one degree.
    estimates = [np.median(g) for g in gaps if len(g) >= 10]
    shift = float(np.clip(np.median(estimates), -1, 1)) if estimates else 0.0
    # Shrink toward the existing physical model on this small pilot.
    weights = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * len(x) * 0.04, x.T @ y)
    return {**BASELINE, "drive_weights": (weights * 0.5).round(8).tolist(), "jaw_zero_deg": shift}


def metrics(results):
    return {
        "endpoint_mm": float(np.mean([r["end_difference_mm"] for r in results])),
        "arm_mae_deg": float(np.mean([r["mae"][:5] for r in results])),
        "jaw_mae_pct_points": float(np.mean([r["mae"][5] for r in results])),
        "yaw_mae_deg": float(np.mean([r["yaw_error_deg"] for r in results])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--install",
        action="store_true",
        help="Save the model fitted without blue as the simulator default",
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    rows, baseline, angles = {}, {}, {}
    for label in TAKES:
        _, meta, sent, measured = read(label)
        trace = []
        baseline[label] = replay(label, BASELINE, trace=trace)
        rows[label] = training_rows(sent, measured, trace[0])
        if label != "1":
            angles[label] = final_yaw(label, meta)
    folds = {}
    evaluated = {}
    for group, test in GROUPS.items():
        labels = training_labels(group)
        cfg = calibrate(rows, labels)
        folds[group] = {
            "training": labels,
            "test": test,
            "weights": cfg["drive_weights"],
            "jaw_zero_deg": cfg["jaw_zero_deg"],
        }
        for label in test:
            evaluated[label] = replay(label, cfg)
            for record in (baseline[label], evaluated[label]):
                record["yaw_error_deg"] = round(
                    abs((record["yaw_deg"] - angles[label] + 45) % 90 - 45), 2
                )
            print(
                label,
                baseline[label]["end_difference_mm"],
                evaluated[label]["end_difference_mm"],
                flush=True,
            )

    def summary(data):
        return metrics([data[l] for l in evaluated])

    model = calibrate(rows, training_labels("blue"))
    report = {
        "folds": folds,
        "estimated_yaw_deg": angles,
        "baseline": baseline,
        "out_of_fold": evaluated,
        "before": summary(baseline),
        "after": summary(evaluated),
    }
    print(report["before"], report["after"], flush=True)
    (OUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.install:
        (ROOT / "configs/home_copy.json").write_text(json.dumps(model, indent=2) + "\n")


if __name__ == "__main__":
    main()
