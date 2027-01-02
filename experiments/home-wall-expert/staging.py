"""Search temporary set-down poses using the measured grasp and table occupancy."""

from functools import lru_cache
from math import atan2, cos, pi, sin

import numpy as np

from geometry import wrap
from motion import bearing, norm, rel, sag, solve, target


def riding(e, i):
    """Bodies actually supported by the held cube, in bottom-up order."""
    upper = []
    lower = i
    for _ in range(7):
        top = next(
            (
                k
                for k in range(8)
                if k != i
                and k not in upper
                and e.support(k, lower)
                and 24.0 < e.pos[k, 2] - e.pos[lower, 2] < 34.0
                and norm(e.pos[k, :2] - e.pos[lower, :2]) < 16.0
            ),
            None,
        )
        if top is None:
            break
        upper.append(top)
        lower = top
    return upper


@lru_cache(None)
def candidates():
    x, y = np.mgrid[106.0:286.0:9.0, -223.0:224.0:9.0]
    return np.column_stack([x.ravel(), y.ravel()])


def usable_wrist(v, body, goal, heading, height):
    """Return the worst wrist margin through the placement and the lift."""
    d = v.params.dynamics
    off = rel(v, body)
    comp = sag(v.gravity) - d.bias
    wrist = min(v.upper[3] - comp[3] - 0.8, 94.0)
    limits = []
    for z in (height, 38.0, 16.5):
        q, _, slack = solve(d.base, target(goal, z), heading, off, wrist)
        cmd = q + comp
        limits.extend([float(np.min(cmd - v.lower)), float(np.min(v.upper - cmd)), slack])
    return min(limits)


def find_stage(v, body, sites, height, avoid=None):
    """Check table patches, then loaded reach and the opening path at each."""
    xy = candidates()
    d = v.params.dynamics
    center = v.e.pos[body]
    others = np.delete(v.e.pos, [body] + riding(v.e, body), axis=0)
    active = others[others[:, 2] > 0]
    delta = xy[:, None, :] - sites[None, :, :2]
    radius = np.linalg.norm(xy - d.base[:2], axis=1)
    near = np.min(np.linalg.norm(xy[:, None, :] - active[None, :, :2], axis=2), axis=1)
    dist = np.min(np.linalg.norm(delta, axis=2), axis=1)
    sweep = np.any((delta[:, :, 0] > -57) & (delta[:, :, 0] < 87) & (abs(delta[:, :, 1]) < 39), 1)
    legal = (radius > 149.0) & (radius < 248.0) & (near > 50.0) & (dist > 60.0) & ~sweep
    if avoid is not None:
        legal &= np.linalg.norm(xy - avoid[:2], axis=1) > 30.0
    alt = np.flatnonzero(legal)
    if not len(alt):
        return None
    score = np.linalg.norm(xy - center[:2], axis=1) - 0.48 * near - 0.12 * dist
    if max(d.sigma) > 1:
        reserve = np.min(np.linalg.norm(xy[:, None, :] - v.e.pos[None, 8:, :2], axis=2), axis=1)
        score += 3.5 * np.maximum(0.0, 115.0 - reserve)
    alt = alt[np.argsort(score[alt])]
    start = bearing(v.e.hand)
    offset = rel(v, body)
    attempts = []
    for j in alt[:20]:
        shelf = np.r_[xy[j], 16.5]
        a = atan2(*(shelf[:2] - d.base[:2])[::-1])
        for y in (start, a, wrap(a + pi / 2), wrap(a - pi / 2)):
            axis = np.array([cos(y), sin(y)])
            along = (active[:, :2] - shelf[:2]) @ axis
            across = (active[:, :2] - shelf[:2]) @ np.array([-axis[1], axis[0]]) + offset[1]
            if np.any((active[:, 2] < 56) & (along > -44) & (along < 85) & (abs(across) < 28)):
                continue
            margin = usable_wrist(v, body, shelf, y, height)
            if margin < -0.3:
                continue
            loss = score[j] + 12.0 * abs(wrap(y - start)) - min(margin, 8.0)
            attempts.append((loss, shelf, y))
        if attempts and len(attempts) >= 4:
            break
    if not attempts:
        return None
    return min(attempts, key=lambda a: a[0])[1:]
