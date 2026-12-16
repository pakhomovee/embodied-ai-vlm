"""Shared fixed transform for the TA wrist renderer and geometric projections."""

import cv2
import numpy as np

# Columns are OpenCV right, down and forward expressed in SAPIEN camera axes.
OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def ta_mount_pose(position, rotation, calibration):
    """Transform the original URDF camera relative to the gripper, in metres."""
    turn = np.diag([-1.0, -1.0, 1.0])
    aim = cv2.Rodrigues(np.deg2rad(calibration["optical_rotvec_deg"]))[0]
    return turn @ position, turn @ rotation @ OPTICAL @ aim @ OPTICAL.T


def lens_from_mount(rotation, calibration):
    """Local optical correction. Translation was fitted in the gripper frame."""
    shift = np.asarray(calibration["wrist_delta_gripper_mm"]) / 1000
    aim = cv2.Rodrigues(np.deg2rad(calibration["wrist_delta_optical_rotvec_deg"]))[0]
    return rotation.T @ shift, OPTICAL @ aim @ OPTICAL.T


def ta_camera_pose(position, rotation, calibration):
    position, rotation = ta_mount_pose(position, rotation, calibration)
    if "wrist_delta_gripper_mm" in calibration:
        p, r = lens_from_mount(rotation, calibration)
        return position + rotation @ p, rotation @ r
    return position, rotation


def near_focus(rgb, depth_m, sigma_px):
    """Approximate the defocus of near surfaces without blurring the distant table."""
    # The tips are approximately 5 cm from the optical center. Give their
    # edges room to spread into the background. Depth is internal to rendering.
    near = ((depth_m > 0) & (depth_m < 0.065)).astype(np.uint8)
    if not near.any() or sigma_px <= 0:
        return rgb
    radius = round(2 * sigma_px)
    expanded = cv2.dilate(near, np.ones((2 * radius + 1,) * 2, np.uint8))
    weight = cv2.GaussianBlur(expanded.astype(np.float32), (0, 0), sigma_px)[..., None]
    soft = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), sigma_px)
    return np.rint(rgb + weight * (soft - rgb)).clip(0, 255).astype(np.uint8)
