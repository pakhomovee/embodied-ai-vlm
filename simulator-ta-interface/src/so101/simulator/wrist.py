"""Shared fixed transform for the TA wrist renderer and geometric projections."""

from functools import lru_cache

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
    return np.rint(weight * close + (1 - weight) * distant).astype(np.uint8)


def wrist_lens(width, height, calibration):
    """Return raster focal length and inverse warp for the delivered wrist RGB and depth."""
    f = calibration["wrist_focal_px"] * height / 480
    k = calibration.get("wrist_k1", 0.0)
    offset = np.asarray(calibration.get("wrist_center_shift_px", [0, 0]), float)
    if offset.shape != (2,) or not np.isfinite(offset).all() or np.any(abs(offset) > 5):
        raise ValueError("Invalid wrist optical center shift")
    return _lens_map(width, height, f, k, *offset * (height / 480))


@lru_cache(maxsize=8)
def _lens_map(width, height, f, k, dx=0., dy=0.):
    if not np.isfinite(k) or not np.isfinite(f) or f <= 0:
        raise ValueError("Invalid wrist lens")
    if not (k or dx or dy):
        return f, None
    # Render a wider pinhole view so even the distorted corners have real samples.
    radius = np.hypot(width + 2 * abs(dx), height + 2 * abs(dy)) / (2 * f)
    if k < 0 and radius >= 2 / (3 * np.sqrt(-3 * k)):
        raise ValueError("Wrist radial polynomial folds inside the image")
    yy, xx = np.indices((height, width), dtype=np.float64)
    center = np.array([width, height]) / 2
    rays = (np.stack([xx, yy], axis=-1) - center - [dx, dy]) / f
    r2 = np.sum(rays**2, axis=-1)
    scale = np.ones_like(r2)
    for _ in range(8):
        v = k * r2 * scale**2
        scale -= (scale * (1 + v) - 1) / (1 + 3 * v)
    raster_f = f * (1 - 4 / min(width, height)) / scale.max()
    raster_f /= 1 + max(2 * abs(dx) / width, 2 * abs(dy) / height)
    warp = center + rays * (raster_f * scale[..., None])
    warp = warp.astype(np.float32)
    warp.setflags(write=False)
    return raster_f, warp
