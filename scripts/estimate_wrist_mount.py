"""Combine USB intrinsics and a CAD bracket prior with an observed fixed-tip pixel."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def estimate(lens, tip):
    # SAPIEN: +X forward, +Y left, +Z up. Camera coordinates below use OpenCV.
    if lens["size"] != [640, 480]:
        raise ValueError("The fingertip was identified on the native 640 x 480 view")
    k, d = np.asarray(lens["K"]), np.asarray(lens["D"])
    if not (0 <= tip[0] < 320 and 240 < tip[1] < 480):
        raise ValueError("Expected the fixed tip in the bottom left of the native wrist image")
    c, s = np.cos(np.deg2rad(25)), np.sin(np.deg2rad(25))
    basis = np.array([[0.0, -1.0, 0.0], [-s, 0.0, c], [-c, 0.0, -s]])
    # Opposite bracket aperture estimated from the integrated mount STL.
    center_mm = np.array([2.5, 71.7, 4.2]) + 5.7 * basis[:, 0]
    # Highest visible point of the curved fixed tip at nominal lens pose.
    landmark_mm = np.array([-11.11, 3.09, -102.20])

    def unit(v):
        return v / np.linalg.norm(v)

    def pixel(rotation):
        p = rotation.T @ (landmark_mm - center_mm)
        q = np.array([-p[1], -p[2], p[0]])
        return cv.projectPoints(q[None], np.zeros(3), np.zeros(3), k, d)[0].ravel()

    x, y = cv.undistortPoints(np.array(tip, dtype=float).reshape(1, 1, 2), k, d).ravel()
    expected = unit(landmark_mm - center_mm)
    observed = basis @ unit(np.array([1.0, -x, -y]))
    axis = np.cross(observed, expected)
    angle = np.arctan2(np.linalg.norm(axis), observed @ expected)
    if angle > np.deg2rad(12):
        raise ValueError("Check that the tip belongs to the illustrated bracket and resolution")
    if angle > 1.0e-10:
        corrected = cv.Rodrigues(unit(axis) * angle)[0] @ basis
    else:
        corrected = basis
    p = np.eye(4)
    p[:3, :3] = corrected
    p[:3, 3] = center_mm / 1000
    return dict(
        lens,
        mount_status="estimated from CAD and one fixed fingertip, not a measured hand-eye transform",
        gripper_from_camera_sapien_m=p.tolist(),
        fixed_point_mm=landmark_mm.tolist(),
        tip_native_px=list(tip),
        projection_before_px=pixel(basis).tolist(),
        projection_after_px=pixel(corrected).tolist(),
        angle_change_deg=float(np.rad2deg(angle)),
        preprocessing="Undistort the USB image with K and D, retaining K, then resize RGB to 192 x 144.",
    )


def rectify(frame, fit):
    if list(frame.shape[1::-1]) != fit["size"]:
        raise ValueError("Unexpected wrist image resolution")
    k = np.array(fit["K"])
    return cv.undistort(frame, k, np.array(fit["D"]), None, k)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--lens", type=Path, required=True)
    p.add_argument("--tip", type=float, nargs=2, required=True, metavar=("U", "V"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    fit = estimate(json.loads(args.lens.read_text()), args.tip)
    with args.out.open("x") as out:
        json.dump(fit, out, indent=2, allow_nan=False)
        out.write("\n")
    print(fit["mount_status"], fit["angle_change_deg"], "deg")
