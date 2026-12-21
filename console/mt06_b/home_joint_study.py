"""Offline sensitivity analysis. Results are never used as a calibration profile."""

import argparse
from pathlib import Path

import numpy as np

from . import home_arm as arm
from . import roll_fit

EARLIER = Path("runs/home-arm/ta-tbwzhz0_/eight-pose-diagnostic.json")


def study(root, earlier=EARLIER):
    cfg = arm.read(root / "settings.json")
    rows = [arm.read(path) for path in sorted(root.glob("pose-*/sample.json"))]
    if len(rows) < arm.c.TA_SCAN.min_views:
        raise ValueError(
            f"Only {len(rows)} usable poses. Need {arm.c.TA_SCAN.min_views} for this diagnostic."
        )
    report = dict(
        views=len(rows),
        final_photo=(root / "final.png").is_file(),
        joint_order=[*arm.NAMES, "wrist_roll"],
        applied=False,
        note="Repeat on separate scans. Roll assumes a fixed camera mount. Scores measure table projection, not grasp accuracy.",
        models={},
    )

    def score(row, offsets):
        return float(
            np.sqrt(np.mean(np.sum(arm.residual(row, offsets, cfg) ** 2, axis=1)))
        )

    def baseline(label, values):
        scores = [score(row, values) for row in rows]
        report["models"][label] = dict(
            degrees=values, mean_mm=float(np.mean(scores)), per_view_mm=scores
        )

    baseline("manual", cfg["manual_deg"])
    if earlier and earlier.is_file():
        prior = arm.read(earlier)
        if prior["joint_order"] != list(arm.NAMES):
            raise ValueError("Earlier fit joint order differs")
        if earlier.parent.resolve() != root.resolve():
            baseline("earlier_eight_pose", prior["fitted_deg"])
            report["earlier_source"] = str(earlier)
    cases = {"four": range(4), "four_plus_roll": range(5)}
    for j, name in enumerate(arm.NAMES):
        cases["manual_" + name] = [i for i in range(4) if i != j]
    for label, active in cases.items():
        try:
            fit = arm.solve(rows, cfg, active=active)
            folds = np.array(
                [
                    arm.solve(rows[:i] + rows[i + 1 :], cfg, active=active)
                    for i in range(len(rows))
                ]
            )
            scores = [score(row, x) for row, x in zip(rows, folds, strict=True)]
            report["models"][label] = dict(
                degrees=fit.tolist(),
                mean_mm=float(np.mean(scores)),
                per_view_mm=scores,
                leave_one_out_span_deg=np.ptp(folds, axis=0).tolist(),
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            report["models"][label] = {"unavailable": str(exc)}
    for label, model in report["models"].items():
        if "unavailable" in model:
            print(label, model["unavailable"])
        else:
            print(
                f"{label:24} {model['mean_mm']:6.3f} mm", np.round(model["degrees"], 3)
            )
    if any(root.glob("pose-*/front.png")):
        report["front_roll"] = roll_fit.analyze_home(root, root / "front-roll")
    path = root / "joint_study.json"
    arm.c.save_json(path, report)
    print(
        "Diagnostic only. Fitted models scored on held-out views. No offsets applied.",
        path,
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--earlier", type=Path, default=EARLIER)
    args = parser.parse_args()
    study(args.session, args.earlier)
