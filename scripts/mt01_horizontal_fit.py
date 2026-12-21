"""Reproduce the stationary MT-01 home pan calibration. Offline, no device access."""

import json

import numpy as np

from scripts import verify_follower_pose as geo
from scripts.check_home_lift import D, LENS, home_correction
from scripts.mt01_wrist_projection import FIT

MEASUREMENTS = geo.ROOT / "experiments/records/mt01-home-horizontal.json"


def fit_pan(data, fit):
    """Fit one angle from two left-coordinate references at each training position."""
    profile = json.loads((D / "installed-home-right.json").read_text())
    base = home_correction(profile)
    q = geo.normalized(profile, data["encoder_ticks"]) + base
    intrinsic = np.array(json.loads(LENS.read_text())["K"])
    mount = np.array(fit["gripper_from_opencv_camera_mm"])
    radius = data["cube_edge_mm"] / 2
    if radius != 14.5 or data["calibration_id"] != "home_right":
        raise ValueError("This fit uses a 29 mm cube and the home_right calibration")

    def residual(row, degrees):
        state = q.copy()
        state[0] += degrees
        camera = geo.gripper(state) @ mount
        return geo.table_residual(camera, np.r_[row["front_xy_mm"], radius],
                                  intrinsic, np.array(row["wrist_uv_px"]))

    rows = [r for r in data["positions"] if r["role"] == "fit"]
    if len(rows) < 2:
        raise ValueError("Need at least two measured placements")

    def errors(degrees):
        values = []
        for row in rows:
            phone_y = row["front_xy_mm"][1]
            ruler_y = data["right_inner_edge_y_mm"] + row["right_gap_mm"] + radius
            wrist_y = phone_y + residual(row, degrees)[1]
            values.extend((wrist_y - phone_y, wrist_y - ruler_y))
        return np.array(values)

    # One-dimensional least squares. The third placement is excluded.
    delta = 0.
    for _ in range(5):
        err = errors(delta)
        slope = (errors(delta + .01) - err) / .01
        delta -= (slope @ err) / (slope @ slope)
    configured = fit["home_pan_delta_deg"]
    return {
        "fitted_pan_delta_deg": round(float(delta), 3),
        "configured_pan_delta_deg": configured,
        "corrected_pan_offset_deg": round(float(base[0] + configured), 4),
        "wrist_minus_phone_depth_left_mm": [
            {"role": r["role"], "before": residual(r, 0).round(2).tolist(),
             "after": residual(r, configured).round(2).tolist()}
            for r in data["positions"]
        ],
    }


if __name__ == "__main__":
    print(json.dumps(fit_pan(json.loads(MEASUREMENTS.read_text()), json.loads(FIT.read_text())),
                     indent=2, allow_nan=False))
