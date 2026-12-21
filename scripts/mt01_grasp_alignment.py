"""Offline geometry for a stationary red cube in a fitted home Lift session."""

import json

import cv2 as cv
import numpy as np

from scripts import verify_follower_pose as geo
from scripts.check_home_lift import LENS
from scripts.lift_reset_path import heights, jaws
from scripts.mt01_wrist_projection import FIT, aligned_offset, matches_home_offset, wrist_grid


def front_center(xy, station):
    """Invert the front projection at the 29 mm cube's mid-height."""
    c, layout = station.cameras, station.layout
    k = np.array([[c.fx_px, 0., c.cx_px], [0., c.fy_px, c.cy_px], [0., 0., 1.]])
    uv = np.asarray(xy, float) * [c.width_px, c.height_px] - 0.5
    ray = cv.undistortPoints(uv.reshape(1, 1, 2), k, np.array(c.distortion))[0, 0]
    left = layout.working_width_m - c.front_from_left_m - layout.mount_edge_margin_m - layout.mount_width_m / 2
    return 1000 * (ray[::-1] * (c.front_height_m - .0145) + [c.front_from_near_m, left])


def fingertip_line(q):
    """Use the centers of the last 5 mm of the two collision meshes."""
    fixed, moving, pivot, axis, limits = jaws()
    t = geo.gripper(q)
    angle = np.interp(q[5], [0, 100], limits)
    u = t @ pivot @ geo.transform(cv.Rodrigues(axis * angle)[0], [0, 0, 0])
    tips = []
    for vertices, pose, dim in ((fixed, t, 2), (moving, u, 1)):
        end = vertices[vertices[:, dim] < vertices[:, dim].min() + 5]
        points = np.einsum("ij,kj->ki", pose[:3, :3], end) + pose[:3, 3]
        tips.append((points.max(0) + points.min(0))[:2] / 2)
    # Orient the line away from the chair so its normal points left.
    near, far = sorted(tips, key=lambda a: a[0])
    d = far - near
    return (far + near) / 2, np.array([-d[1], d[0]]) / np.linalg.norm(d)


def initial_center(session):
    """Use the first clear top regions before the approach can obscure the cube."""
    from so101.config import compose_run

    count = (40 + session.stride - 1) // session.stride
    front = [f["xy"] for f, _ in session.regions[:count] if f and f["pixels"] >= 50]
    if front:
        xy = np.median(front, axis=0)
        if session.front_destination == "ta_single":
            from console.mt06_b.home_arm import single_front_points

            return single_front_points((xy * [640, 480] - .5)[None])[0, :2]
        return front_center(xy, compose_run("lift_env").setup)
    return None


def steering(session):
    """Compare sent targets to measured poses, with the current home pan fit.

    Assume a stationary cube during the initial approach. Stop at first close
    or five seconds. Never count an unexecuted forecast as a sent command.
    """
    if session.targets is None:
        return {"available": False, "reason": "No sent targets in this run"}
    center = initial_center(session)
    if center is None:
        return {"available": False, "reason": "No clear initial front red region"}
    fit = json.loads(FIT.read_text())
    if not matches_home_offset(session.offset, fit):
        raise ValueError("The home camera fit and logged joint offsets differ")
    offset = aligned_offset(np.r_[fit["offset_degrees"], 0.], fit)

    def miss(q):
        mid, left = fingertip_line(q)
        return round(float(left @ (center - mid)), 2)

    rows = []
    for j, (front, wrist) in enumerate(session.regions):
        i = j * session.stride
        if session.times[i, 0] > 5:
            break
        end = min(i + session.stride, len(session.angles))
        used = session.logits[j, :end - i]
        if np.any(used > 0):
            break
        q = session.angles[i] + offset
        target = session.targets[end - 1] + offset
        rows.append({
            "first_step": i + 1,
            "last_sent_step": end,
            "seconds": round(float(session.times[i, 0]), 3),
            "front_red_px": front["pixels"] if front else 0,
            "wrist_red_px": wrist["pixels"] if wrist else 0,
            "cube_left_mm": miss(q),
            "cube_left_at_target_mm": miss(target),
            "height_mm": round(float(min(heights(q))), 2),
            "pan_target_minus_read_deg": round(float(target[0] - q[0]), 3),
            "pan_next_read_minus_read_deg": (
                round(float(session.angles[end, 0] - session.angles[i, 0]), 3)
                if end < len(session.angles) else None
            ),
        })
    return {
        "available": bool(rows),
        "pan_offset_deg": round(float(offset[0]), 4),
        "initial_depth_left_mm": center.round(2).tolist(),
        "approach": rows,
    }


def alignment(session):
    """Estimate a stationary cube's location from two independent image measurements.

    The wrist centroid is only an approximation when a finger obscures the
    cube. Report the two estimates separately. Neither changes any targets.
    """
    center = initial_center(session)
    if center is None:
        return {"available": False, "reason": "No clear initial front red region"}
    lens = json.loads(LENS.read_text())
    fit = json.loads(FIT.read_text())
    if not matches_home_offset(session.offset, fit):
        raise ValueError("The home camera fit and logged joint offsets differ")
    grid = None
    if session.wrist_plane_mm is not None:
        fit["projection_plane_z_mm"] = -session.wrist_plane_mm
        grid = wrist_grid(lens, fit)

    offsets, low = [], []
    for j, (top, wrist) in enumerate(session.regions):
        if not wrist or wrist["pixels"] < 900:
            continue
        i = j * session.stride
        # Frame receipt time is known, but exposure may be earlier.
        t = session.times[i, 0] - session.ages[j, 1]
        q = session.offset + [np.interp(t, session.times[:, 0], col) for col in session.angles.T]
        uv = np.array(wrist["xy"]) * lens["size"] - .5
        if grid is not None:
            uv = cv.remap(grid, uv.astype(np.float32).reshape(1, 1, 2), None, cv.INTER_LINEAR)[0, 0]
        if np.any(uv < 0) or np.any(uv >= lens["size"]):
            continue
        camera = geo.gripper(q) @ np.asarray(fit["gripper_from_opencv_camera_mm"])
        try:
            delta = geo.table_residual(camera, np.r_[center, 14.5], np.asarray(lens["K"]), uv)
        except ValueError:
            continue  # The observed patch cannot be projected onto this table.
        offsets.append(delta)
        if i >= 25 and max(heights(q)) <= 29:
            origin, left = fingertip_line(q)
            low.append({
                "step": i + 1,
                "front_pixels": top["pixels"] if top else 0,
                "wrist_pixels": wrist["pixels"],
                "cube_left_mm_from_initial_front": round(float((center - origin) @ left), 1),
                "cube_left_mm_from_wrist": round(float((center + delta - origin) @ left), 1),
            })
    return {
        "available": bool(offsets),
        "front_depth_left_mm": center.round(1).tolist(),
        "wrist_samples": len(offsets),
        "median_wrist_minus_front_mm": np.median(offsets, axis=0).round(1).tolist() if offsets else None,
        "both_tips_below_cube_top": low,
    }
