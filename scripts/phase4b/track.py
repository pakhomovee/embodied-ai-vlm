"""Optical reconstruction using the frozen unified profile. No physics inputs."""

import itertools
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from scripts.phase4 import reconstruct as r
from scripts.phase4.benchmark import dist
from scripts.phase4.validate import native

OUT = r.ROOT / "runs/phase4b"
TRACK = OUT / "tracks"
TASKS = ["sort", "lift", "stack"]


def keys():
    return [(t, e) for t in TASKS for e in range(50 if t == "lift" else 100)]


def roles(t):
    return ["red"] if t == "lift" else ["red", "green"]


def floor_track(obs, arms, task):
    """Table hypothesis from the overhead camera alone, gated by support and tool clearance."""
    n = len(obs[0])
    i = np.arange(n)
    p, A, err = r.planar(obs, 30, np.full(n, 15.0))
    # Refine yaw and XY jointly around the coarse 5 degree solution.
    for _ in range(3):
        hit = r.predict(p, A, obs, 30)
        J = np.stack(
            [r.predict(p + d, A, obs, 30) - hit for d in r.AXES[:2]]
            + [
                r.predict(p, r.rot(np.tile([0.0, 0.0, 0.04], (n, 1))) @ A, obs, 30)
                - hit
            ],
            -1,
        )
        rhs = obs[3] - hit
        W = 1 / np.hypot(1, rhs / 3)
        H = J.transpose(0, 2, 1) * W[:, None]
        step = np.linalg.solve(H @ J + np.eye(3) * 0.1, (H @ rhs[..., None]))[:, :, 0]
        p[:, :2] += step[:, :2].clip(-1, 1)
        A = r.rot(np.c_[i * 0, i * 0, 0.04 * step[:, 2].clip(-1, 1)]) @ A
    err = abs(r.predict(p, A, obs, 30) - obs[3]).mean(1)
    tools = np.stack(
        [
            r.shift(x + B @ [14, 0, -98], r.timing(task)["front"])
            for x, B, _ in arms.values()
        ],
        axis=1,
    )
    gap = dist(tools - p[:, None]).min(1)
    visible = (obs[5] > 1300) & obs[4].all(1) & ~obs[6] & (err < 6)
    # A single view cannot tell a carried object from a resting one near the jaws.
    good = visible & (gap > 55)
    if task == "stack":
        good &= i < min(np.flatnonzero(gap < 55), default=n)
    return p, A, err, visible, good, gap


def bridge(p, A, quality):
    """Short unsupported gaps can be displayed but cannot become measurements."""
    known = np.flatnonzero(quality < 2)
    quality[quality >= 2] = 3
    for a, b in itertools.pairwise(known):
        if b == a + 1:
            continue
        if b - a <= 6:
            u = np.arange(1, b - a) / (b - a)
            p[a + 1 : b] = p[a] + u[:, None] * (p[b] - p[a])
            end = r.align(A[a : a + 1], A[b : b + 1])[0]
            A[a + 1 : b] = (
                r.rot(u[:, None] * cv2.Rodrigues(end @ A[a].T)[0].ravel()) @ A[a]
            )
            quality[a + 1 : b] = 2
    return quality


def solve(obs, arms, t, omit=-1):
    delay = r.timing(t)["front"]
    # Completely blank the withheld features, including area and visibility.
    used = list(obs)
    if omit >= 0:
        u = obs[omit]
        used[omit] = (
            *u[:3],
            np.zeros_like(u[3]),
            np.zeros_like(u[4]),
            np.zeros_like(u[5]),
            np.ones_like(u[6]),
        )
    p, A, q, _, sig = r.solve(used, arms, stack=t == "stack", omit=omit, delay=delay)
    n = len(p)
    i = np.arange(n)
    plane, U, err, vis, good, gap = floor_track(used[0], arms, t)
    if omit != 0:
        # Align measurements to robot time by bracketing the effective image time.
        a = np.flatnonzero(good)
        if len(a) > 1:
            tm = a + delay
            j = np.searchsorted(tm, i).clip(1, len(a) - 1)
            lo, hi = a[j - 1], a[j]
            ok = (hi - lo <= 3) & (i >= tm[0]) & (i <= tm[-1]) & good
            w = (i - lo - delay) / (hi - lo)
            p[ok] = (plane[lo] + (plane[hi] - plane[lo]) * w[:, None])[ok]
            A[ok] = U[np.where(w < 0.5, lo, hi)[ok]]
            q[ok] = 1
            sig[ok, 0] = np.maximum(1, err[ok] * 0.5)
            sig[ok, 1] = np.deg2rad(5)
    fresh = np.stack(
        [(a[5] > (360 if j == 0 else 1800)) & ~a[6] for j, a in enumerate(used)], 1
    )
    q[~fresh.any(1)] = 3
    q[(q == 0) & (fresh.sum(1) < 2)] = 1
    bridge(p, A, q)
    sig[q >= 2] = np.nan
    return p, A, q, sig, np.c_[plane, err, vis, good, gap]


def run(key):
    t, e = key
    dest = TRACK / f"{t}-{e}.npz"
    if dest.exists():
        return
    cams, arms = r.cameras(t, e, "unified")
    raw = [r.read(t, e, c[0]) for c in cams]
    out = {s: np.c_[p / 1000, r.quat(R), j] for s, (p, R, j) in arms.items()}
    for role in roles(t):
        obs = [r.observation(c, a, role) for c, a in zip(cams, raw, strict=True)]
        p, A, q, sig, plane = solve(obs, arms, t)
        out[role] = np.c_[p / 1000, r.quat(A), q, sig[:, 0] / 1000, sig[:, 1]]
        out[role + "_floor"] = plane
        out[role + "_visible"] = np.stack(
            [(o[5] > (360 if j == 0 else 1800)) & ~o[6] for j, o in enumerate(obs)], 1
        )
        for j, c in enumerate(cams):
            dt = r.timing(t)[c[0]]
            err = native(p, A, c, raw[j], role, 30, dt)
            held = np.full(len(p), np.nan)
            if e % 5 in [1, 3]:
                h, B, _, _, _ = solve(obs, arms, t, j)
                held = native(h, B, c, raw[j], role, 30, dt)
                held[~np.delete(out[role + "_visible"], j, 1).any(1)] = np.nan
            out[role + "_" + c[0]] = np.c_[err, held]
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(dest)
    print(t, e, flush=True)


if __name__ == "__main__":
    TRACK.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(min(os.cpu_count() or 2, 5)) as pool:
        list(pool.map(run, keys()))
