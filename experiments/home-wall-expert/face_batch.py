"""Batch the four-face geometric tests for all eligible stock in one observation.

Raw angles and the final control still use the ordinary scalar arm solver.
The intermediate clearance/ranking arrays are discarded after this query.
"""

from math import pi

import numpy as np

from clearance import boxes
from geometry import HOME_ZERO, L1, L2, TWIST, A, B, face_angle, wrap
from tilted_patch import batch_ik


def kinematics(base, q):
    """Batched geometry.fk for a set of joint targets."""
    pan, lift, elbow, flex, roll = np.radians(q + HOME_ZERO).T
    theta = pi / 2 - lift - elbow - flex
    along = np.stack((np.cos(pan), -np.sin(pan), np.zeros_like(pan)), axis=1)
    lateral = np.stack((np.sin(pan), np.cos(pan), np.zeros_like(pan)), axis=1)
    up = np.array([0.0, 0.0, 1.0])
    d = along * np.cos(theta)[:, None] + up * np.sin(theta)[:, None]
    down = along * np.sin(theta)[:, None] - up * np.cos(theta)[:, None]
    beta = roll - TWIST
    x = -d * np.cos(beta)[:, None] - lateral * np.sin(beta)[:, None]
    y = -d * np.sin(beta)[:, None] + lateral * np.cos(beta)[:, None]
    a = A - lift
    b = B - lift - elbow
    shift = (
        base
        + along * (30.3992 + L1 * np.cos(a) + L2 * np.cos(b))[:, None]
        + up * (L1 * np.sin(a) + L2 * np.sin(b))[:, None]
        - 0.1778 * lateral
        + 159.2274 * down
        + 7.9 * x
        - 0.218121 * y
    )
    return shift, np.stack((x, y, down), axis=2)


def solve_many(base, positions, angles, offsets, wrist):
    """Same reach test and tilt increments as motion.solve."""
    radius = np.linalg.norm(positions[:, :2] - base[:2], axis=1)
    tip = np.radians(np.clip(0.59 * (radius - 122.0), -32.0, 0.0))
    qs = None
    for step in range(15):
        q, slack = batch_ik(base, positions, angles, offsets, tip)
        if qs is None:
            qs = q
            limits = slack
            okay = (radius < 122.0) & (q[:, 3] <= wrist + 1.0) & (slack >= 0.15)
        else:
            qs[~okay] = q[~okay]
            limits[~okay] = slack[~okay]
        okay |= ((slack >= 1.0) & (q[:, 3] <= wrist + 0.06)) | (tip >= np.deg2rad(53.0))
        if okay.all():
            break
        add = np.clip(np.maximum((1.0 - slack) / 2.6, (q[:, 3] - wrist) * 0.65), 0.25, 6.0)
        tip += np.where(okay, 0.0, np.radians(add))
    return qs, tip, limits


def opening(e, idx, yaw):
    """Planar separation using the two fingers' full sweep."""
    p = e.pos[idx]
    delta = e.pos[None, :, :] - p[:, None, :]
    enabled = (
        (delta[:, :, 2] >= -23)
        & (np.max(abs(delta[:, :, :2]), axis=2) <= 95)
        & (np.arange(len(e.pos)) != idx[:, None])
    )
    ca, sa = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    a = delta[:, :, 0] * ca + delta[:, :, 1] * sa
    b = -delta[:, :, 0] * sa + delta[:, :, 1] * ca
    theta = np.array([face_angle(o) for o in e.rot])[None, :] - yaw[:, None]
    co, si = np.cos(theta), np.sin(theta)
    r = 14.5 * (abs(co) + abs(si))
    out = np.full(len(idx), 200.0)
    for center, width, height in ((-25.0, 10.0, 8.0), (26.0, 33.0, 8.5)):
        u = a - center
        gap = np.maximum.reduce(
            (
                abs(u) - width - r,
                abs(b) - height - r,
                abs(u * co + b * si) - abs(co) * width - abs(si) * height - 14.5,
                abs(b * co - u * si) - abs(si) * width - abs(co) * height - 14.5,
            )
        )
        out = np.minimum(out, np.min(np.where(enabled, gap, 200.0), axis=1))
    return out


def housing(v, p, indices, rows, q):
    e = v.e
    result = np.full(len(indices), 100.0)
    if not len(rows) or not len(v.shell):
        return result
    points, rot = kinematics(v.params.dynamics.base, q)
    delta = e.pos[None, :, :] - p[rows, None, :]
    installed = (delta[:, :, 2] > 25.0) & ((delta[:, :, :2] ** 2).sum(2) < 152**2)
    a, b = np.nonzero(installed)
    if not len(a):
        return result
    centers = (e.pos[b] - points[a])[:, None, :] @ rot[a]
    half = abs(rot[a].transpose(0, 2, 1) @ e.rot[b]).sum(2) * 14.5
    limits = np.array(v.shell)
    sep = np.maximum(centers - limits[None, :, 1], limits[None, :, 0] - centers) - half[:, None, :]
    np.minimum.at(result, rows[a], np.max(sep, axis=2).min(axis=1))
    return result


def swept(v, p, rows, arrival):
    """Test the 14 poses of the open wrist arc against installed work."""
    result = np.full(len(p), 100.0)
    if not len(rows) or v.e.grip >= 0:
        return result
    pos = v.e.pos[:8]
    dist = pos[None, :, :] - p[rows, None, :]
    a, b = np.nonzero((dist[:, :, 2] > 35.0) & (np.linalg.norm(dist[:, :, :2], axis=2) < 150.0))
    if not len(a):
        return result
    f = np.linspace(0.06, 1.0, 14)
    q = v.q + (arrival - v.q)[:, None, :] * f[None, :, None]
    point, rot = kinematics(v.params.dynamics.base, q.reshape(-1, 5))
    point = point.reshape(len(rows), 14, 3)[a]
    rot = rot.reshape(len(rows), 14, 3, 3)[a]
    local = (pos[b, None] - point)[:, :, None, :] @ rot
    half = abs(rot).sum(2) * 14.5
    limits = boxes(44)
    gap = (
        np.maximum(limits[None, None, :, 0] - local, local - limits[None, None, :, 1])
        - half[:, :, None, :]
    )
    np.minimum.at(result, rows[a], np.max(gap, axis=3).min(axis=(1, 2)))
    return result


def faces(v, bodies):
    """Return a local table of per-body face costs for the current query."""
    if not bodies:
        return {}
    d = v.params.dynamics
    e = v.e
    noise = max(d.sigma)
    idx = np.repeat(bodies, 4)
    yaw = np.array([wrap(face_angle(e.rot[b]) + h * pi / 2.0) for b in bodies for h in range(4)])
    m = len(yaw)
    p = e.pos[idx]
    gaps = opening(e, idx, yaw)
    delta = e.pos[None, :, :] - p[:, None, :]
    guard = (delta[:, :, 2] > 25.0) & ((delta[:, :, :2] ** 2).sum(2) < 152.0**2)
    nearby = np.flatnonzero(guard.any(1))
    high = (p[:, 2] < 24.0) & (e.pos[:8, 2].max() > 61.0)
    arcs = np.flatnonzero(
        high & ((delta[:, :8, 2] > 35) & (np.linalg.norm(delta[:, :8, :2], axis=2) < 150.0)).any(1)
    )
    shells = np.repeat(nearby, 4)
    # Evaluate the full set in one IK pass per tilt iteration.
    ordering = np.concatenate([np.arange(m), np.arange(m), shells, arcs])
    xyz = p[ordering].copy()
    xyz[m : 2 * m, 2] += 41.0
    xyz[2 * m : 2 * m + len(shells), 2] += np.tile([0.0, 0.0, 19.0, 42.0], len(nearby))
    xyz[2 * m + len(shells) :, 2] += np.maximum(
        15.0,
        46.0
        - np.minimum(
            31.0, 0.94 * np.maximum(0.0, 128.0 - np.linalg.norm(p[arcs, :2] - d.base[:2], axis=1))
        ),
    )
    off = np.zeros((3, len(xyz)))
    off[0, : 2 * m] = -19.5
    off[0, 2 * m : 2 * m + len(shells)] = np.tile([-21.0, -15.0, -19.0, -20.0], len(nearby))
    off[0, 2 * m + len(shells) :] = -21.0
    off[2, : 2 * m] = 0.6
    off[2, 2 * m :] = 1.0
    wrist = min(93.0, v.upper[3] + d.bias[3] - 1.0)
    q, tip, slack = solve_many(d.base, xyz, yaw[ordering], off, wrist)
    pick = q[:m]
    # Penalties follow the original source and lift tests in motion.py.
    checks = q[: 2 * m]
    penalty = (
        6 * np.maximum(0.0, 2.0 - slack[: 2 * m])
        + 1.4 * np.degrees(tip[: 2 * m])
        + 5.0 * np.maximum(0.0, checks[:, 2] - 56.0)
    )
    penalty += (
        np.maximum(0.0, np.maximum(checks - d.bias - v.upper, v.lower - (checks - d.bias))).sum(axis=1)
        * 10.0
    )
    cost = penalty[:m] + penalty[m:] + abs(pick[:, 0] - v.q[0]) * 0.15 + abs(pick[:, 4] - v.q[4]) * 0.16
    carrier = housing(v, p, idx, shells, q[2 * m : 2 * m + len(shells)])
    arc = swept(v, p, arcs, q[2 * m + len(shells) :])
    extra = np.maximum(0.0, 2.0 - gaps) * 20 + np.maximum(0.0, 4.0 - carrier) * 38
    if noise > 1.0:
        danger = high & (carrier < 85.0)
        reserve = min(32.0, 15.0 + 1.45 * noise)
        extra += danger * (36.0 * np.maximum(0.0, reserve - carrier) + 9.0 * np.maximum(0.0, 5.0 - arc))
        axis = np.column_stack((np.cos(yaw), np.sin(yaw)))
        pads = p[:, None, :2] + np.array([50.0, -25.0])[None, :, None] * axis[:, None, :]
        gap = np.min(
            np.linalg.norm(pads[:, :, None, :] - e.pos[None, None, 8:, :2], axis=-1), axis=(1, 2)
        )
        extra += 3.0 * np.maximum(0.0, 78.0 - gap) + 2.0 * abs(pick[:, 4])
        points, rot = kinematics(d.base, pick)
        landmarks = np.array(
            [
                [0.0, 0.0, 6.0],
                [-76.0, 0.0, -9.0],
                [-5.0, 40.0, -70.0],
                [8.0, 76.0, -74.0],
                [-22.0, 74.0, -90.0],
            ]
        )
        guards = landmarks @ rot.transpose(0, 2, 1) + points[:, None, :]
        keep = np.linalg.norm(guards[:, :, None, :] - e.pos[None, None, 8:, :], axis=-1).min((1, 2))
        extra += 9.0 * np.maximum(0.0, min(99.0, 47.0 + 4.7 * noise) - keep)
        work = np.linalg.norm(e.pos[:8, :2] - v.params.layout.copy, axis=1) <= 90.0
        dist = np.linalg.norm(pads[:, :, None, :] - e.pos[None, None, :8, :2], axis=-1).min(1)
        extra += (3.0 * np.maximum(0.0, 43.0 - dist) * (work & (np.arange(8) != idx[:, None]))).sum(1)
    else:
        extra += high * 50.0 * np.maximum(0.0, 4.0 - arc)
    table = {}
    for k, i in enumerate(idx):
        risk = None
        if noise >= 9 and p[k, 2] < 24.0 and p[k, 0] < 105.0:
            weight = float(np.clip((185.0 - p[k, 0]) / 76.0, 0.0, 1.0))
            risk = weight * (3.25 * abs(abs(pick[k, 4]) - 90.0) + 125.0 * (1.0 + np.cos(yaw[k])))
            if gaps[k] < 0 or carrier[k] < 0:
                risk += 300.0 * weight
        table.setdefault(int(i), []).append(
            (float(yaw[k]), float(gaps[k]), pick[k, 4], cost[k], [extra[k]], risk)
        )
    return table
