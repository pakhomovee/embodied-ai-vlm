"""Offline demo geometry fit. All lengths in millimetres, angles in degrees."""

import json
from functools import lru_cache

import cv2
import numpy as np
import sapien
from omegaconf import OmegaConf

from console.mt06_b import calibrate as c
from scripts import replay_ta_fixed as replay
from scripts.geometry_samples import OFFSETS, OUT, events, frame
from so101.config import compose_run
from so101.simulator.cameras import wrist_board_pose
from so101.simulator.front import source_pixels
from so101.simulator.wrist import OPTICAL

PROFILE = "station_8490"


@lru_cache(None)
def cfg(task, early):
    return compose_run(
        task + "_env",
        [f"setup={PROFILE}"]
        + (["setup.front_view=sort_A"] if early and task == "sort" else []),
    ).setup


@lru_cache(None)
def model(task, side):
    return OmegaConf.to_container(cfg(task, False).arm.ta[side], resolve=True)


@lru_cache(None)
def joints(task):
    a = replay.archive(task)
    vals = replay.demo_degrees(np.stack(a["observation.state"]), cfg(task, False).arm)
    return {i: vals[a["episode_index"] == i] for i in np.unique(a["episode_index"])}


@lru_cache(None)
def top(task, early):
    cam = cfg(task, early).cameras
    p = (
        np.array(
            [cam.front_from_near_m, 0.6 - cam.front_from_left_m, cam.front_height_m]
        )
        * 1000
    )
    R = (
        sapien.Pose(q=cam.front_orientation_wxyz).to_transformation_matrix()[:3, :3]
        @ OPTICAL
    )
    K = np.array([[cam.fx_px, 0, cam.cx_px], [0, cam.fy_px, cam.cy_px], [0, 0, 1.0]])
    return p, R, K, np.array(cam.distortion), cam.front_edge_radius_px


def pixels(xyz, cam):
    # Newton inversion of the same continued ray field used by the renderer.
    p, R, K, D, radius = cam
    a = (xyz.reshape(-1, 3) - p) @ R
    ray = a[:, :2] / a[:, 2:]
    delta = ray * K.diagonal()[:2]
    uv = K[:2, 2] + delta * np.minimum(
        1, radius / np.maximum(np.linalg.norm(delta, axis=1, keepdims=True), 1)
    )
    for _ in range(6):
        y = source_pixels(uv[:, None] + [[0, 0], [0.01, 0], [0, 0.01]], K, D, radius)
        jac = (y[:, 1:] - y[:, :1]).transpose(0, 2, 1) * 100
        uv -= np.linalg.solve(jac, (y[:, 0] - ray)[..., None])[..., 0]
    return uv.reshape(*xyz.shape[:-1], 2)


def fk(q, side, m):
    p = np.tile(
        np.array([22.36485, 119 if side == "right" else 481, 2.40026])
        + m["root_delta_world_mm"],
        (len(q), 1),
    )
    R = np.tile(np.eye(3), (len(q), 1, 1))
    for (xyz, basis), angle in zip(
        c.BASES, np.deg2rad(q[:, :5] + m["joint_delta_deg"]).T, strict=True
    ):
        p += R @ xyz
        rot = np.zeros_like(R)
        rot[:, 0, 0] = rot[:, 1, 1] = np.cos(angle)
        rot[:, 0, 1] = -np.sin(angle)
        rot[:, 1, 0] = np.sin(angle)
        rot[:, 2, 2] = 1
        R = R @ basis @ rot
    return p, R


B = wrist_board_pose().to_transformation_matrix()
SQUARE = np.array([[-16, -16], [16, -16], [16, 16], [-16, 16]])
PCB = B[:3, 3] * 1000 + SQUARE @ B[:3, 1:3].T


def boards(q, side, m):
    p, R = fk(q, side, m)
    return p[:, None, :] + PCB @ R.transpose(0, 2, 1)


def crop(im, uv):
    H = cv2.getPerspectiveTransform(np.float32(64 + 1.5 * SQUARE), np.float32(uv))
    return cv2.warpPerspective(
        im,
        H,
        (128, 128),
        flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR,
        borderValue=(210,) * 3,
    ), H


def frames(task, ep, side):
    start, color = events()[task, ep, side]
    path = joints(task)[ep]
    ts = [start + d for d in OFFSETS if 0 <= start + d < len(path)]
    q = path[ts, 0:6] if side == "left" else path[ts, -6:]
    return q, ts, color


@lru_cache(None)
def templates():
    result = []
    # PCB plus a narrow rim from three fitting frames. Each box includes
    # the complete board, with the wire facing up in local coordinates.
    for task, ep, side, x, y, w, h in [
        ("sort", 0, "left", 41, 56, 57, 50),
        ("sort", 1, "right", 42, 76, 55, 44),
        ("lift", 0, "right", 49, 19, 54, 54),
    ]:
        q, ts, _ = frames(task, ep, side)
        corners = pixels(boards(q, side, model(task, side)), top(task, ep < 49))
        im = cv2.imread(str(frame(task, ep, "front", ts[4])), 0)
        patch = crop(im, corners[4])[0][y - 3 : y + h + 3, x - 3 : x + w + 3]
        for W, H in [(54, 48), (60, 50), (54, 55), (49, 44), (63, 56)]:
            result.append(cv2.resize(patch, (W + 6, H + 6)))
    return result


def detect(im, uv):
    if (
        not np.isfinite(uv).all()
        or np.max(abs(uv.mean(0) - [320, 240])) > 400
        or cv2.contourArea(uv.astype("float32")) < 600
    ):
        return None
    tile, H = crop(im, uv)
    best = 0.52
    result = None
    for template in templates():
        score = cv2.matchTemplate(tile, template, cv2.TM_CCOEFF_NORMED)
        _, val, _, loc = cv2.minMaxLoc(score)
        if val > best:
            h, w = template.shape
            ctr = np.float32(loc) + [(w - 1) / 2, (h - 1) / 2]
            coords = ctr + SQUARE * [(w - 6) / 32, (h - 6) / 32]
            pts = cv2.perspectiveTransform(np.float32(coords[None]), H)[0]
            if (pts.min(0) > 1).all() and (pts.max(0) < [638, 478]).all():
                result = (val, pts)
                best = val
    return result


PHI = np.arange(16) * np.pi / 8
DIR = np.array([np.cos(PHI), np.sin(PHI)])


def contour(im, green):
    b, g, r = cv2.split(im.astype("int16"))
    mask = (
        (g > 55) & (g - np.maximum(r, b) > 24)
        if green
        else (r > 65) & (r - np.maximum(g, b) > 40)
    )
    cs = cv2.findContours(
        mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    if not cs:
        return None
    biggest = max(cs, key=cv2.contourArea)
    if cv2.contourArea(biggest) < 5000:
        return None
    return cv2.convexHull(biggest)[:, 0].tolist()


def extract():
    cases = replay.cases(PROFILE)
    samples = []
    for (task, ep, side), (start, color) in events().items():
        q, ts, _ = frames(task, ep, side)
        cam = top(task, ep < 49)
        corners = pixels(boards(q, side, model(task, side)), cam)
        row = cases[task, ep]
        for t, angles, uv in zip(ts, q, corners, strict=True):
            board = detect(cv2.imread(str(frame(task, ep, "front", t)), 0), uv)
            wrist = None
            if t - start <= -8 and color in ("red", "green"):
                view = "wrist" if task != "sort" else side + "_wrist"
                wrist = contour(
                    cv2.imread(str(frame(task, ep, view, t))), color == "green"
                )
            if board is None and wrist is None:
                continue
            samples.append(
                {
                    "task": task,
                    "ep": ep,
                    "side": side,
                    "q": angles.tolist(),
                    "t": t,
                    "dt": t - start,
                    "cube": [
                        float(row[f"{color}_{k}"]) for k in ("x_m", "y_m", "yaw_rad")
                    ],
                    "board": None if board is None else board[1].tolist(),
                    "score": None if board is None else board[0],
                    "wrist": wrist,
                }
            )
        if ep % 20 == 0:
            print(task, ep, side, len(samples), flush=True)
    (OUT / "landmarks.json").write_text(json.dumps(samples))


if __name__ == "__main__":
    extract()
