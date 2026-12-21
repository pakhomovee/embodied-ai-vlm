"""Reproduce the TA replay geometry from compact, episode-indexed measurements."""

from pathlib import Path

import cv2 as cv
import numpy as np

with np.load(Path(__file__).with_name("geometry.npz")) as archive:
    data = dict(archive)
DIR = data["directions"]
FIX, MOV, PIV = data["fixed"], data["moving"], data["pivot"]
ORIG = {s: data[s + "_camera"] for s in ("right", "left")}


def read():
    rows = []
    for side in ORIG:

        def get(name, side=side):
            return data[side + "_" + name]

        for j, task in enumerate(get("task")):
            frames = np.where(
                (get("sample5") == task) & (get("sample6") == get("episode")[j])
            )[0]
            rows.append(
                {
                    "side": side,
                    "task": str(task),
                    "i": int(get("episode")[j]),
                    "hold": get("hold")[j],
                    "q": get("q")[j : j + 1],
                    "t": 0,
                    "v": get("cube")[j],
                    "jaw": get("jaw")[j],
                    "frames": frames,
                }
            )
    return rows


def samples(rows, side):
    idx = np.concatenate([d["frames"] for d in rows])
    return tuple(data[f"{side}_sample{i}"][idx] for i in range(8))


def fk(q, side):
    p = np.tile(data[side + "_root"], (len(q), 1))
    r = np.tile(np.eye(3), (len(q), 1, 1))
    for offset, basis, angle in zip(
        data["offsets"], data["bases"], np.deg2rad(q[:, :5]).T, strict=True
    ):
        p += np.einsum("ijk,k->ij", r, offset)
        c, s = np.cos(angle), np.sin(angle)
        r = r @ basis
        a = r[:, :, 0] * c[:, None] + r[:, :, 1] * s[:, None]
        r[:, :, 1] = r[:, :, 1] * c[:, None] - r[:, :, 0] * s[:, None]
        r[:, :, 0] = a
    return p, r


# Same optical, silhouette and closure residuals as the original archive fit.
def finger(x, s, lm):
    f, m, truth = lm
    pos, rot, focal = optics(x, s)

    def proj(v):
        local = (v - pos) @ rot
        return local[..., :2] * focal / local[..., 2:3] + [320, 240]

    a, b = proj(f), proj(m)
    fixed = a[np.argmax(a[:, 0] - a[:, 1])]
    moving = b[np.arange(len(b)), np.argmin(b[:, :, 0] + b[:, :, 1], axis=1)]
    return np.c_[np.tile(fixed, (len(b), 1)), moving] - truth


def optics(x, s):
    c = ORIG[s]
    return (
        c[:3, 3] + x[8:11],
        c[:3, :3] @ cv.Rodrigues(np.deg2rad(x[11:14]))[0],
        data["focal"] * np.exp(x[14] * 0.01),
    )


def vertices(x, s, samp):
    qs, cube = samp[:2]
    delay = x[15]
    j = 3 + int(np.floor(delay))
    q = qs[:, j, :] + (delay + 3 - j) * (qs[:, j + 1, :] - qs[:, j, :])
    p, r = fk(q + x[:5], s)
    p += x[5:8]
    pos, rot, focal = optics(x, s)
    a = np.einsum("ijk,ikl->ijl", cube - p[:, None, :], r) - pos
    pts = a @ rot
    return pts[:, :, :2] * focal / np.maximum(pts[:, :, 2:], 20.0) + [320.0, 240.0]


def projection(x, s, samp):
    obs, trunc = samp[2:4]
    uv = vertices(x, s, samp)
    pred = np.max(np.einsum("ijk,lk->ijl", uv, DIR), axis=1)
    err = pred - obs
    return np.where(trunc, np.minimum(err, 0), err)


def closure(data, s):
    q = np.array([d["q"][d["t"]] for d in data])
    cube = np.array([np.r_[d["v"][:2], 15] for d in data])
    angles = np.array([d["jaw"] for d in data])

    def err(x):
        p, r = fk(q[:, :5] + x[:5], s)
        p += x[5:8]
        local = np.einsum("ij,ijk->ik", cube - p, r)
        h = p[:, 2] + np.minimum(
            np.einsum("ij,kj->ik", r[:, 2], FIX).min(1),
            np.einsum("ij,kj->ik", np.einsum("ij,ijk->ik", r[:, 2], angles), MOV).min(1)
            + r[:, 2] @ PIV[:3, 3],
        )
        return np.c_[
            (local[:, 0] - 7.1) / 4.0,
            local[:, 1] / 7.0,
            (h - 3) / 3.0,
            np.minimum(h, 0) / 1.5,
        ]

    return err
