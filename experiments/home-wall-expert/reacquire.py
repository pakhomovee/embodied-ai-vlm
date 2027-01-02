"""Identify a small placement error while both fingers still surround the cube."""

import numpy as np

from decision import Decision, move, trailing
from geometry import fk
from local_grip import local_error
from motion import bearing, norm, rel


def release_count(v, i, site):
    # Only real gripper openings at this site count. A stage release
    # elsewhere and another controller's bookkeeping are irrelevant.
    return sum(
        a[2] and not b[2] and a[3] == i and norm(a[5][i] - site) < 12.0
        for a, b in zip(v.history, v.history[1:])
    )


def after_open(v, g, i, k, opened):
    if opened > 12 or max(v.params.dynamics.sigma) <= 1.0:
        return
    e = v.e
    if release_count(v, i, g.sites[k]) > 2:
        return
    option = local_error(v, g, k, i, allow_edge=True)
    if option is None:
        return
    status = option[-1]
    if not e.settled(status.ids, v.tol.settle):
        return Decision(v.action(v.last, False), "release", i, k, "wait for quiet contact-free work")
    return Decision(
        v.action(v.last, True),
        "repinch",
        i,
        k,
        "close around stationary misaligned cell",
        check=(i, k, g.inspect(e)),
    )


def in_place_grasp(v, g):
    """Recognize a recent open-close cycle using physical records only."""
    if not v.close or max(v.params.dynamics.sigma) <= 1.0 or v.e.grip == -2:
        return
    h = v.history
    count = trailing(h, lambda rec: rec[2], limit=38)
    if not 0 < count < min(len(h), 38):
        return
    available = h[:-count]
    spread = trailing(available, lambda rec: not rec[2], limit=14)
    if spread < 4 or spread > 12 or spread >= len(available):
        return
    release = available[-1 - spread]
    i = release[3]
    if i < 0 or v.e.grip not in (-1, i):
        return
    start = available[-1]
    point = start[5][i]
    distance = np.linalg.norm(g.sites - point, axis=1)
    k = int(np.argmin(distance))
    if (
        distance[k] > 6.0
        or v.params.target[k] != v.params.colors[i]
        or norm(point - release[5][i]) > 11.0
    ):
        return
    # A student may already have moved away after opening.
    m = fk(v.params.dynamics.base, start[1])
    off = m[:3, :3].T @ (point - m[:3, 3])
    limit = 12.4 if g.below[k] < 0 else 10.0
    if not (12.8 < -off[0] < 19 and abs(off[1]) < limit and abs(off[2]) < 9.0):
        return
    if v.e.grip != i or v.e.opposed_ticks < 24:
        if count >= 16 and v.e.grip < 0:
            return Decision(v.action(v.last, False), "withdraw", i, k, "empty local grasp")
        return Decision(v.action(v.last, True), "repinch", i, k, "confirm a new load")
    # Lift only enough to take weight off the interface. In-place
    # correction does not require another crossing above the wall.
    if any(x[5][i, 2] > g.sites[k, 2] + 3.5 for x in h[-count:]):
        return
    if count > 30:
        return
    aim = point.copy()
    aim[2] = g.sites[k, 2] + 5.5
    yaw = bearing(m)
    return Decision(
        move(v, aim, yaw, rel(v, i), True, 0.15, fine=True), "lower", i, k, "unload for recentering"
    )


def raised_here(v, i, site):
    if max(v.params.dynamics.sigma) <= 1.0:
        return False
    n = trailing(v.history, lambda a: a[2])
    if not 0 < n < len(v.history):
        return False
    before = v.history[-1 - n]
    if norm(before[5][i] - site) > 8.0:
        return False
    return any(
        h[5][i, 2] > site[2] + 3.5 and norm(h[5][i, :2] - site[:2]) < 9.0 for h in v.history[-n:]
    )
