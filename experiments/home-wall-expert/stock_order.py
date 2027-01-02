"""Collect indispensable nearby stock before upper levels obstruct a low grasp."""

import numpy as np


def nearby(params):
    d = params.dynamics
    if d.delay < 3 or not 1.0 < max(d.sigma) < 7.0 or max(map(len, params.wall)) < 3:
        return {}
    sites = params.sites()
    result = {}
    for i, (color, x, y, _) in enumerate(params.layout.stock):
        places = [k for k, c in enumerate(params.target) if c == color]
        if len(places) < 2 or len(places) < params.colors.count(color):
            continue
        if max(sites[places, 2]) < 65 or min(sites[places, 2]) > 50:
            continue
        gap = float(np.linalg.norm(sites[:, :2] - (x, y), axis=1).min())
        if gap < 76.0:
            result[i] = gap
    return result


def urgency(v, status):
    priority = {}
    for i, gap in nearby(v.params).items():
        # Do not pursue an optional spare or reach past occupied work to
        # recover it. A displaced cube needs its own live clearance check.
        if i in status.ids or v.e.pos[i, 2] > 24.0 or not v.e.quiet[i]:
            continue
        if np.linalg.norm(v.e.pos[i, :2] - v.params.layout.stock[i][1:3]) > 8.0:
            continue
        if not v.e.clear(i):
            continue
        c = v.params.colors[i]
        need = sum(status.ids[k] < 0 and label == c for k, label in enumerate(v.params.target))
        if need < 2:
            continue
        priority[i] = 260.0 + (76.0 - gap) * 4.0
    return priority
