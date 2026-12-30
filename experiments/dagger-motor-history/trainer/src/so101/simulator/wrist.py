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


def focus_by_depth(rgb, depth_m, near_sigma_px, response):
    """Interpolate optical blur in inverse depth for the carrier-mounted lens."""
    if near_sigma_px <= 0:
        return rgb
    near, far = response["near_m"], response["far_m"]
    h, w = depth_m.shape
    # A position-buffer zero is empty space, not a surface at the lens.
    distance = np.where(depth_m > 0, np.maximum(depth_m, near), far)
    weight = np.clip((1 / distance - 1 / far) / (1 / near - 1 / far), 0, 1)
    weight = cv2.GaussianBlur(weight, (0, 0), near_sigma_px)[..., None]
    # A half-resolution pass keeps the broad near-field filter inexpensive.
    small = cv2.resize(rgb, (max(w // 2, 1), max(h // 2, 1)), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), near_sigma_px / 2)
    close = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)
    distant = cv2.GaussianBlur(rgb, (0, 0), response["far_sigma_px"] * h / 480)
    image = np.rint(weight * close + (1 - weight) * distant).astype(np.uint8)
    if "exposure_target" in response:
        # The recorded wrist cameras boost exposure as dark blocks and tape
        # enter the frame. Meter this frame only so resets stay deterministic.
        mean = sum(cv2.mean(image)[:3]) / 3
        gain = 1 + response["exposure_strength"] * (1 - mean / response["exposure_target"])
        image = cv2.convertScaleAbs(image, alpha=float(np.clip(gain, 0.8, 1.2)))
    return image
