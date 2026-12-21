"""Estimate joint zeros, base position, PCB and camera relative to the gripper."""

import json
from itertools import product

import cv2
import numpy as np

from console import geometry as g
from scripts.fit_diagnostic import solve
from scripts.geometry_fit import (
    DIR,
    OUT,
    PCB,
    fk,
    model,
    pixels,
    source_pixels,
    top,
)

GROUPS = [("lift", "right"), ("stack", "right"), ("sort", "right"), ("sort", "left")]
KEYS = [
    "joint_delta_deg",
    "root_delta_world_mm",
    "wrist_delta_gripper_mm",
    "wrist_delta_optical_rotvec_deg",
]
VERTICES = np.array(list(product([-15.0, 15.0], repeat=3)))


def unpack(m):
    return np.r_[
        np.concatenate([m[k] for k in KEYS]),
        100 * np.log(m["wrist_focal_px"] / g.data["focal"]),
        np.zeros(3),
    ]


def update(x):
    return {
        **{
            k: x[a:b].tolist()
            for k, a, b in zip(KEYS, [0, 5, 8, 11], [5, 8, 11, 14], strict=True)
        },
        "wrist_focal_px": float(g.data["focal"] * np.exp(x[14] * 0.01)),
    }


def wrist_data(rows):
    centers = np.array([r["cube"] for r in rows])
    rotations = np.array(
        [cv2.Rodrigues(np.array([0.0, 0.0, yaw]))[0] for yaw in centers[:, 2]]
    )
    xyz = (
        VERTICES @ rotations.transpose(0, 2, 1)
        + np.c_[centers[:, :2] * 1000, np.full(len(rows), 15.0)][:, None, :]
    )
    observed = []
    truncated = []
    for r in rows:
        pts = np.asarray(r["wrist"])
        support = pts @ DIR
        corners = pts[support.argmax(0)]
        observed.append(support.max(0))
        truncated.append(((corners < 2) | (corners > [637, 477])).any(1))
    return (
        np.array([r["q"] for r in rows]),
        xyz,
        np.array(observed),
        np.array(truncated),
    )


def wrist(x, side, data):
    q, xyz, observed, truncated = data
    p, R = fk(q, side, update(x))
    origin, axes, f = g.optics(x, side)
    P = ((xyz - p[:, None]) @ R - origin) @ axes
    uv = P[:, :, :2] * f / np.maximum(P[:, :, 2:], 20) + [320, 240]
    diff = (uv @ DIR).max(1) - observed
    return np.where(truncated, np.minimum(0, diff), diff)


def board_data(rows, task):
    cams = [top(task, False), top(task, True)]
    ids = np.array([int(r["ep"] < 49) for r in rows])
    uv = np.array([r["board"] for r in rows])
    _p, _R, K, D, radius = cams[0]
    observed = source_pixels(uv, K, D, radius)
    return (
        np.array([r["q"] for r in rows]),
        np.array([a[0] for a in cams])[ids],
        np.array([a[1] for a in cams])[ids],
        observed,
        uv,
        ids,
        cams,
    )


def board(x, side, data, native=False):
    q, cam, axes, observed, uv, ids, cams = data
    p, R = fk(q, side, update(x))
    points = PCB @ R.transpose(0, 2, 1) + p[:, None]
    origin = cam + x[15:18]
    direction = points - origin[:, None]
    points = origin[:, None] + direction * (
        (15 - origin[:, None, 2:]) / direction[:, :, 2:]
    )
    if native:
        pred = np.zeros_like(uv)
        for k in np.unique(ids):
            pred[ids == k] = pixels(points[ids == k], cams[k])
        return pred - uv
    P = (points - cam[:, None]) @ axes
    return (P[:, :, :2] / P[:, :, 2:] - observed) * 570


def metrics(err):
    return np.round(np.percentile(err, [50, 90]), 3).tolist()


def fit_top(rows, task):
    observations = []
    for t, side in GROUPS:
        if t != task:
            continue
        samples = [
            r
            for r in rows
            if r["task"] == t
            and r["side"] == side
            and r["ep"] % 5 != 3
            and r["board"]
            and r["score"] > 0.6
        ]
        observations.append((side, unpack(model(t, side)), board_data(samples, t)))

    def residual(d):
        return np.concatenate(
            [board(np.r_[x[:15], d], s, data).mean(1) for s, x, data in observations]
        )

    return solve(residual, [25, 30, 55], 8)


def fit(rows, task, side, shift):
    base = unpack(model(task, side))
    samples = [r for r in rows if r["task"] == task and r["side"] == side]
    split = lambda test: [r for r in samples if (r["ep"] % 5 == 3) == test]
    train = split(False)
    origin = base.copy()
    base[15:] = shift
    b = board_data([r for r in train if r["board"] and r["score"] > 0.6], task)
    w = wrist_data(
        [r for r in train if r["wrist"]],
    )
    fingers = [g.data[side + "_lm" + str(i)] for i in range(3)]
    close = [
        r
        for r in g.read()
        if r["side"] == side and r["task"] == task and r["i"] % 5 != 3
    ]
    closure = g.closure(close, side)

    def residual(d):
        x = base + d
        bp = board(x, side, b).mean(1)
        shape = wrist(x, side, w)
        return np.concatenate(
            [
                (bp / 9).ravel() / np.sqrt(len(bp)),
                (shape / 35).ravel() / np.sqrt(shape.size),
                (g.finger(x, side, fingers) / 18).ravel() / np.sqrt(len(fingers[2])),
                closure(x).ravel() / np.sqrt(len(close)),
                d[:15]
                / np.array(
                    [
                        0.7,
                        0.7,
                        0.7,
                        0.7,
                        1.0,
                        2.0,
                        2.0,
                        1.0,
                        2.0,
                        2.0,
                        2.0,
                        1.0,
                        1.0,
                        1.0,
                        3.0,
                    ]
                )
                * 0.15,
            ]
        )

    # Normalize per evidence source before robust regression.
    delta = solve(
        lambda d: residual(d) * 30,
        [0.6, 0.6, 0.6, 0.6, 1, 2, 2, 1, 2, 2, 2, 1, 1, 1, 3, 0, 0, 0],
        1,
    )
    x = base + delta
    check = split(True)
    bv = board_data([r for r in check if r["board"]], task)
    wv = wrist_data([r for r in check if r["wrist"]])

    def score(y):
        return {
            "board": metrics(np.linalg.norm(board(y, side, bv, True).mean(1), axis=1)),
            "wrist": metrics(np.mean(abs(wrist(y, side, wv)), axis=1)),
            "jaw": metrics(
                np.linalg.norm(g.finger(y, side, fingers).reshape(-1, 2), axis=1)
            ),
        }

    print(task, side, np.round(delta, 2), score(origin), score(x), flush=True)
    return {
        "model": update(x),
        "before": score(origin),
        "after": score(x),
        "board_n": len(bv[0]),
        "wrist_n": len(wv[0]),
    }


def export(result):
    from omegaconf import OmegaConf

    from scripts.geometry_samples import ROOT

    folder = ROOT / "configs/geometry"
    folder.mkdir(exist_ok=True)
    for task, shift in result["top_mm"].items():
        arms = {s: result[t + "_" + s]["model"] for t, s in GROUPS if t == task}
        patch = {
            "arm": {"ta": arms},
            "cameras": {"front_viewpoint_delta_m": (np.array(shift) / 1000).tolist()},
        }
        (folder / f"{task}.yaml").write_text(
            "# Experimental demo reprojection fit. Not hardware settings.\n"
            + OmegaConf.to_yaml(patch)
        )


if __name__ == "__main__":
    rows = json.loads((OUT / "landmarks.json").read_text())
    shifts = {task: fit_top(rows, task) for task in ("lift", "stack", "sort")}
    print(shifts, flush=True)
    result = {
        task + "_" + side: fit(rows, task, side, shifts[task]) for task, side in GROUPS
    }
    result["top_mm"] = shifts
    (OUT / "fit.json").write_text(json.dumps(result, indent=2))
    export(result)
