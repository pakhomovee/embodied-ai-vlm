"""Check an open-jaw pickup against installed bodies, including low rows."""

import numpy as np

from clearance import boxes
from geometry import fk
from motion import solve, target
from residual import innovation_scale, sag


def open_gap(hand, bodies):
    """Conservative support distance for each component of the open hand."""
    limits = boxes(44)
    relative = (bodies - hand[:3, 3]) @ hand[:3, :3]
    low = limits[:, 0, None, :] - relative[None, :, :]
    high = relative[None, :, :] - limits[:, 1, None, :]
    half = np.abs(hand[:3, :3]).sum(axis=0) * 14.5
    sep = np.max(np.maximum(low, high) - half, axis=2)
    return float(sep.min())


def wall_cost(v, i, installed, yaw):
    e = v.e
    d = v.params.dynamics
    p = e.pos[i]
    ids = [b for b in installed if b >= 0 and b != i]
    if not ids:
        return 0.0
    walls = e.pos[ids]
    walls = walls[np.linalg.norm(walls[:, :2] - p[:2], axis=1) < 126.0]
    if not len(walls):
        return 0.0
    comp = sag(v.gravity) - d.bias
    wrist = min(94.0, v.upper[3] - comp[3] - 0.8)
    margin = 300.0
    # At these heights a downward approach sweeps both fingers and the
    # fixed links near the top of a low wall. Keep a reserve for the
    # drift expected while the descent and closure are still queued.
    for dz, depth in ((0.0, 19.0), (10.0, 26.0), (34.0, 26.0), (52.0, 26.0)):
        q, _, _ = solve(d.base, target(p, p[2] + dz), yaw, (-depth, 0.0, 1.0), wrist)
        gap = open_gap(fk(d.base, q), walls)
        margin = min(margin, gap)
    sigma = np.asarray(d.sigma) * innovation_scale(d.servo_ticks, d.rho, d.delay + 4)
    horizontal = np.linalg.norm(p[:2] - d.base[:2]) * np.radians(sigma[0])
    reserve = float(np.clip(18.0 + 1.3 * horizontal, 22.0, 36.0))
    return float(min(460.0, 11.0 * max(0.0, reserve - margin) + 7.0 * max(0.0, 7.0 - margin)))


def account(v, i, options, status, cache):
    """Return original costs on wall regrips and outside congested areas."""
    if max(v.params.dynamics.sigma) < 9.0 or v.e.pos[i, 2] > 24.0 or i in status.ids or v.e.grip >= 0:
        return options
    result = []
    for cost, angle, margin in options:
        key = ("work", i, angle)
        if key not in cache:
            cache[key] = wall_cost(v, i, status.ids, angle)
        result.append((cost + cache[key], angle, margin))
    return sorted(result)
