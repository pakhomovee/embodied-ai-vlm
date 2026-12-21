"""Wrist projection shared by MT-01 home Lift and the virtual comparison."""

import cv2 as cv
import numpy as np

from scripts import verify_follower_pose as geo

FIT = geo.ROOT / "configs/mt01_home_wrist.json"


def aligned_offset(base, fit):
    """Apply the home table yaw once, keeping the wrist-to-gripper mount fixed."""
    if not np.allclose(base[:5], fit["offset_degrees"], atol=.001, rtol=0):
        raise ValueError("The home wrist projection was fitted with different joint offsets")
    offset = np.array(base, dtype=float, copy=True)
    offset[0] += fit["home_pan_delta_deg"]
    return offset


def matches_home_offset(offset, fit):
    """Old logs retain the original table frame. New corrected logs include the yaw."""
    base = np.r_[fit["offset_degrees"], 0.]
    return any(np.allclose(offset, ref, atol=.001, rtol=0) for ref in (base, aligned_offset(base, fit)))


def wrist_grid(lens, fit, *, target_view=None):
    """Map training pixels to rectified home pixels at the plane of the fingertips."""
    k = np.asarray(lens["K"])
    desired, desired_k = (geo.mount(lens), k) if target_view is None else target_view
    measured = np.asarray(fit["gripper_from_opencv_camera_mm"])
    w, h = lens["size"]
    v, u = np.indices((h, w))
    homogeneous = np.stack([u, v, np.ones_like(u)], axis=-1)
    rays = np.einsum("ij,hwj->hwi", desired[:3, :3] @ np.linalg.inv(desired_k), homogeneous)
    if np.any(rays[..., 2] >= 0):
        raise ValueError("Target plane is outside the wrist view")
    depth = (fit["projection_plane_z_mm"] - desired[2, 3]) / rays[..., 2]
    pts = desired[:3, 3] + rays * depth[..., None]
    xyz = np.einsum("ji,hwj->hwi", measured[:3, :3], pts - measured[:3, 3])
    if np.any(xyz[..., 2] <= 0):
        raise ValueError("Source rays are behind the wrist camera")
    pixels = np.einsum("ij,hwj->hwi", k, xyz)
    return (pixels[..., :2] / pixels[..., 2:]).astype(np.float32)


def remap_wrist(frame, grid):
    """The input is already rectified with the USB lens calibration."""
    if frame.shape[:2] != grid.shape[:2]:
        raise ValueError("Unexpected rectified wrist frame size")
    return cv.remap(frame, grid, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
