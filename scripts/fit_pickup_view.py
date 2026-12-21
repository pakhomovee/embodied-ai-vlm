"""Offline fingertip-constrained fit. No commands or calibration writes."""

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from . import verify_follower_pose as geo
    from .align_iphone import table_xy
else:
    import verify_follower_pose as geo
    from align_iphone import table_xy

D = geo.OUT / "manual-check"


def load(path):
    return json.loads(path.read_text())


def tip_from_outline(paths):
    """Midpoint of the fixed tip's flat crest near the original hand annotation."""
    candidates = []
    for path in paths:
        pts = np.asarray(path)
        # Require the rising left edge and near-vertical right edge of the same finger.
        if not (
            np.any((pts[:, 0] < 222) & (pts[:, 1] > 325))
            and np.any((pts[:, 0] > 259) & (pts[:, 0] < 279) & (pts[:, 1] > 338))
        ):
            continue
        top = pts[pts[:, 1] == pts[:, 1].min()]
        if len(top) < 2 or not (285 < top[0, 1] < 328 and 7 <= np.ptp(top[:, 0]) <= 24):
            continue
        center = (top.min(0) + top.max(0)) / 2
        if abs(center[0] - 255) < 22:
            candidates.append(center)
    if len(candidates) != 1:
        raise ValueError("Check fixed-tip outline manually")
    return candidates[0]


def measurements(raw):
    rows = np.array(
        [
            [
                0,
                0,
                *p["ticks"],
                p["skew_ms"],
                *p["cubes"]["red"]["table_mm"],
                *p["cubes"]["red"]["center_px"],
            ]
            for p in raw["pairs"]
        ]
    )
    if (
        len(rows) < 10
        or not raw["all_torque_off"]
        or raw["sent_commands"] != 0
        or not np.isfinite(rows).all()
        or np.max(rows[:, 8]) > 60
        or np.max(np.ptp(rows[:, 2:8], 0)) > 4
        or np.max(np.ptp(rows[:, 9:], 0)) > 4
    ):
        raise ValueError("Need a stationary red cube and stable read-only capture")
    return rows


def transform_at(fit, ticks):
    q = (np.array(ticks[:5]) - 2047.5) * geo.SCALE
    q[:4] += fit["joint_bias_from_2047_5_degrees"]
    return geo.gripper(q) @ np.asarray(fit["gripper_from_opencv_camera_mm"])


def check_cube(fit, K, rows):
    row = np.median(rows, 0)
    T = transform_at(fit, row[2:8])
    cube = np.r_[row[9:11], 14.5]
    estimate = geo.centroid(T, cube, K)
    delta = geo.table_residual(T, cube, K, row[11:13])
    return {
        "uv_px": estimate.tolist(),
        "error_px": float(np.linalg.norm(estimate - row[11:13])),
        "delta_mm": delta.tolist(),
        "error_mm": float(np.linalg.norm(delta)),
    }


def green_comparison(fit, K, ticks, data):
    # A separate, stationary optical check after the second capture. The wrist's
    # right boundary crops the cube, so exclude the right side and the centroid.
    xy = np.median([table_xy(*np.mean(r["phone"][0]["box"], axis=0)) for r in data], axis=0)
    boxes = np.asarray([r["wrist"][0]["bounds"] for r in data])
    if np.min(boxes[:, 0] + boxes[:, 2]) < 636 or np.min(boxes[:, :2]) < 4:
        raise ValueError("Expected clipping at the right boundary only")
    actual = np.median(np.c_[boxes[:, :2], boxes[:, 1] + boxes[:, 3] - 1], axis=0)
    offset = np.array([[a, b, c] for a in [-14.5, 14.5] for b in [-14.5, 14.5] for c in [0.0, 29.0]])
    uv = geo.project(transform_at(fit, ticks), np.r_[xy, 0.0] + offset, K, None)
    expected = np.r_[uv.min(0), uv[:, 1].max()]
    if np.any(uv[[uv[:, 0].argmin(), uv[:, 1].argmin(), uv[:, 1].argmax()], 0] >= 636):
        raise ValueError("A predicted extremum is also clipped")
    return {
        "table_xy_mm": xy.tolist(),
        "left_top_bottom_px": actual.tolist(),
        "predicted_px": expected.tolist(),
        "residual_px": (actual - expected).tolist(),
    }


def compute():
    batches = []
    for i, name in enumerate(["home", "rotated"], 1):
        xy = np.array(load(D / f"board-{name}.json")["xy_mm"])
        samples = [json.loads(line) for line in (D / f"wrist-board-0{i}.jsonl").read_text().splitlines()]
        batches.append((xy, samples))
    raw = [load(D / f"pickup-0{i}.json") for i in [1, 2]]
    tips = np.array([tip_from_outline(r["edges"]) for r in raw])
    capture, repeat = map(measurements, raw)
    if (
        np.max(np.ptp(tips, axis=0)) > 2
        or np.max(np.abs(np.median(capture, 0)[2:8] - np.median(repeat, 0)[2:8])) > 4
    ):
        raise ValueError("Inconsistent fingertip or pose")
    lens = load(geo.OUT / "wrist.json")
    K = np.array(lens["K"])
    landmark = (lens["fixed_point_mm"], tips[0])
    fitted = geo.analyze(batches, lens, load(D / "installed-home-right.json"), repeat, fingertip=landmark)
    baseline = load(D / "lift-adjusted-check.json")
    rows = {
        name: np.loadtxt(D / f"{name}.csv", delimiter=",")
        for name in ["center", "offset", "lift-live", "lift-adjusted"]
    }
    rows["pickup-01"] = capture
    rows["pickup-02"] = repeat
    summary = {"fingertip_rectified_px": tips.tolist(), "measurements": {}, "models": {}}
    for name, r in rows.items():
        median = np.median(r, axis=0)
        summary["measurements"][name] = {
            "n": len(r),
            "max_skew_ms": float(max(r[:, 8])),
            "table_xy_mm": median[9:11].tolist(),
            "uv_px": median[11:13].tolist(),
        }
    for name, m in [("grid", baseline), ("anchored", fitted)]:
        tip = geo.project(np.array(m["gripper_from_opencv_camera_mm"]), np.array([landmark[0]]), K, None)[0]
        summary["models"][name] = {
            "tip_rectified_px": tip.tolist(),
            "tip_error_px": float(np.linalg.norm(tip - tips[1])),
            "held_out_board_rms_px": m["summary_rms_px"]["held_out_px"],
            "red": {k: check_cube(m, K, r) for k, r in rows.items()},
            "green": green_comparison(m, K, raw[-1]["after"], load(D / "pickup-green.json")),
        }
    return summary, fitted, geo.simulation_camera(lens, fitted)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    summary, fit, camera = compute()
    args.out.mkdir(exist_ok=False, parents=True)
    for name, report in [("comparison", summary), ("fit", fit), ("sim-camera", camera)]:
        (args.out / f"{name}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for key, m in summary["models"].items():
        print(key, "held out", round(m["held_out_board_rms_px"], 2), "tip", round(m["tip_error_px"], 2))
        print("red errors in mm", {k: round(v["error_mm"], 2) for k, v in m["red"].items()})
        print("green edges", m["green"])
