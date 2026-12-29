"""Fit the initial table pose of a known-size TA cube to its overhead silhouette."""

import cv2
import numpy as np
import sapien

from .front import calibrated_rays, rebase_rays, source_pixels
from .wrist import OPTICAL


def table_points(pixels, station, height, *, rendered=False):
    """Intersect real or rendered camera rays with a horizontal plane, in metres."""
    c = station.cameras
    intrinsic = np.array([[c.fx_px, 0, c.cx_px], [0, c.fy_px, c.cy_px], [0, 0, 1.0]])
    distortion = np.array(c.distortion)
    if rendered:
        pixels = np.asarray(pixels, float).reshape(-1, 2)
        if c.visual_profile is not None:
            from .aligned import front_grid

            pixels = front_grid(pixels)
        uv = source_pixels(pixels, intrinsic,
                           distortion, c.front_edge_radius_px)
    else:
        uv = calibrated_rays(pixels, intrinsic, distortion)
    pose = sapien.Pose(q=c.front_orientation_wxyz).to_transformation_matrix()
    shift = c.front_viewpoint_delta_m if rendered else None
    if rendered and c.visual_profile is not None:
        from .aligned import viewpoint

        shift = viewpoint(shift)
    if shift is not None:
        uv = rebase_rays(uv, pose[:3, :3] @ OPTICAL, c.front_height_m, shift)
    directions = np.einsum("ni,ji->nj", np.c_[uv, np.ones(len(uv))], pose[:3, :3] @ OPTICAL)
    lens = np.array([c.front_from_near_m, station.layout.working_width_m - c.front_from_left_m,
                     c.front_height_m])
    if shift is not None:
        lens += shift
    return lens[:2] + directions[:, :2] * ((height - lens[2]) / directions[:, 2:])


def fit_cube(contour, station, size_m=0.030):
    """Fit the eight projected corners, including visible sides and parallax.

    Once rays are intersected with the cube's middle plane, the top and bottom
    faces project as two scaled squares. Fit their combined outline over one
    quarter turn. Compare extreme points along evenly spaced directions so
    printed markings and nonuniform contour point density have little influence.
    """
    half = size_m / 2
    if np.asarray(contour).size < 8:
        raise ValueError("Invalid cube silhouette")
    points = table_points(contour, station, half)
    if not np.isfinite(points).all():
        raise ValueError("Invalid cube silhouette")
    camera = station.cameras
    lens = [camera.front_from_near_m, station.layout.working_width_m - camera.front_from_left_m]
    z = camera.front_height_m
    scales = (z - half) / (z - np.array([0, size_m]))
    phi = np.arange(72) * (2 * np.pi / 72)
    directions = np.stack((np.cos(phi), np.sin(phi)))
    measured = np.einsum("ni,ij->nj", points - lens, directions).max(axis=0)
    angle = np.deg2rad(np.arange(0, 90, 0.25))
    theta = phi - angle[:, None]
    radius = half * (np.abs(np.cos(theta)) + np.abs(np.sin(theta)))
    center = (points.mean(axis=0) - lens) + np.zeros((len(angle), 2))
    for _ in range(3):
        bounds = np.einsum("ni,ij->nj", center, directions) + radius
        scale = np.where(bounds > 0, scales[1], scales[0])
        center = np.einsum("nj,ij->ni", measured / scale - radius, directions) * (2 / len(phi))
    residual = np.max((np.einsum("ni,ij->nj", center, directions) + radius)[:, :, None] * scales, axis=2) - measured
    rms = np.sqrt(np.mean(residual**2, axis=1))
    best = rms.argmin()
    return center[best] + lens, float(angle[best]), float(rms[best])


def sort_initial_poses(frames_bgr, station):
    """Use only the stationary opening frames. No arm states or outcomes enter the fit."""
    frames = np.asarray(frames_bgr)
    c = station.cameras
    if frames.ndim != 4 or not len(frames) or frames.shape[1:] != (c.height_px, c.width_px, 3):
        raise ValueError("Expected full-resolution front frames")
    b, g, r = np.median(frames, axis=0).transpose(2, 0, 1)
    masks = {"red": (r > 65) & (r - np.maximum(g, b) > 40),
             "green": (g > 55) & (g - np.maximum(r, b) > 24)}
    result = {}
    for role, mask in masks.items():
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        contour = max(contours, key=cv2.contourArea, default=None)
        if contour is None or not 350 < cv2.contourArea(contour) < 5500:
            raise ValueError(f"No clear {role} cube in initial front frames")
        center, yaw, rms = fit_cube(contour, station)
        if rms > 0.004:
            raise ValueError(f"Unreliable {role} silhouette ({1000*rms:.1f} mm RMS)")
        result[role] = (center, yaw, rms)
    return result
