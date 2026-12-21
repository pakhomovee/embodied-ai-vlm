"""Estimate sparse cube poses using the recorded wrist silhouette and a physics prior.

This is conditional reconstruction, never a camera metric. The top image is
excluded so it can independently falsify the pose where the cube is visible.
"""

import argparse
import json
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import sapien

from scripts.diagnostic_replay import (
    OUT,
    PROFILE,
    adjust,
    camera,
    optical_pose,
    recording,
    replay,
    schedule,
    set_pose,
)

CORNERS = np.array(list(product([-0.015, 0.015], repeat=3)))


def silhouette(im, green):
    b, g, r = cv2.split(im.astype(np.int16))
    mask = (
        (g > 55) & (g - np.maximum(r, b) > 24)
        if green
        else (r > 65) & (r - np.maximum(g, b) > 40)
    )
    cs = cv2.findContours(
        mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    if not cs or max(map(cv2.contourArea, cs)) < 5000:
        return None
    return cv2.drawContours(
        np.zeros((120, 160), "uint8"), [max(cs, key=cv2.contourArea) // 4], -1, 1, -1
    )


def estimate(pose, cam, mask):
    if mask is None:
        return pose, None
    p, R = optical_pose(cam)
    K = cam.get_intrinsic_matrix()
    prior = pose.to_transformation_matrix().astype(float)

    def evaluate(x):
        M = prior.copy()
        M[:3, 3] += R @ x[:3] / 1000
        M[:3, :3] = R @ cv2.Rodrigues(np.deg2rad(x[3:]))[0] @ R.T @ prior[:3, :3]
        world = CORNERS @ M[:3, :3].T + M[:3, 3]
        M[2, 3] -= min(0.0, world[:, 2].min())
        world[:, 2] -= min(0.0, world[:, 2].min())
        rays = (world - p) @ R
        if rays[:, 2].min() <= 0.01:
            return 10.0, M, 0.0
        uv = (rays @ K.T)[:, :2] / rays[:, 2:]
        shape = cv2.convexHull(np.rint(uv / 4).astype("int32"))
        pred = cv2.fillConvexPoly(np.zeros_like(mask), shape, 1)
        iou = cv2.countNonZero(pred & mask) / cv2.countNonZero(pred | mask)
        penalty = 0.012 * np.sum((x / [5, 5, 4, 8, 8, 8]) ** 2)
        return 1 - iou + penalty, M, iou

    x = np.zeros(6)
    initial = evaluate(x)[2]
    for step in (4.0, 2.0, 1.0, 0.5, 0.25):
        for _ in range(3):
            candidates = [x] + [
                x + d
                for d in np.vstack((np.eye(6), -np.eye(6))) * step * [1, 1, 1, 2, 2, 2]
            ]
            x = min(candidates, key=lambda v: evaluate(v)[0])
    _, M, iou = evaluate(x)
    if iou < 0.45 or iou <= initial:
        return pose, [initial, initial]
    return sapien.Pose(M), [initial, iou]


def reconstruct(ep, fit):
    env = replay.replay_env("sort", ep, PROFILE)
    try:
        path, requests = replay.initialize(env, replay.cases(PROFILE)["sort", ep])
        if fit:
            adjust(env, fit, ep)
        times = schedule(ep, len(path))
        prior = {}
        ticks = replay.replay_frames(env, path, requests, stop_at_terminal=False)
        for t in range(max(times) + 1):
            if t:
                next(ticks)
            if t in times:
                prior[t] = {name: cube.pose for name, cube in env.cubes.items()}
        videos = {
            s: recording("sort", ep, s + "_wrist", times, len(path))
            for s in ("right", "left")
        }
        result = {}
        for t, (side, dt) in times.items():
            set_pose(env, path[t])
            env.world.scene.update_render()
            color = "green" if side == "left" else "red"
            mask = silhouette(videos[side][t], side == "left")
            poses = prior[t]
            poses[color], score = estimate(poses[color], camera(env.world, side), mask)
            result[t] = {k: v.p.tolist() + v.q.tolist() for k, v in poses.items()}
            result[t]["fit_iou"] = score
        (OUT / "poses").mkdir(exist_ok=True)
        (OUT / "poses" / f"{ep}.json").write_text(json.dumps(result, indent=2))
    finally:
        env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fit", type=Path)
    ap.add_argument("--episodes", type=int, nargs="+", default=[43, 68])
    args = ap.parse_args()
    for ep in args.episodes:
        reconstruct(ep, json.loads(args.fit.read_text()) if args.fit else None)
