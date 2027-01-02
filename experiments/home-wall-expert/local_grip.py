"""Reacquire a just-released cube without sweeping back across the wall.

The final withdrawal and its independent check are still required. This is
a fresh grasp. Neither pad is used to push a block under the previous grip.
"""

import numpy as np

from geometry import face_angle
from motion import bearing, norm, rel, turn
from scoring import TABLE


def local_error(v, geom, k, i, *, allow_edge=False):
    """Return a proposed repair only while the same unloaded cell is in reach."""
    e = v.e
    col, level = geom.cells[k]
    if e.grip != -1 or max(v.params.dynamics.sigma) <= 1:
        return
    if level >= 3:
        # A small offset at the top of an isolated column can often be
        # corrected by a second stationary closure. The caller must wait
        # for all installed bodies to be quiet and clear before closing.
        return high_error(v, geom, k, i)
    if not e.quiet[i]:
        return
    if e.touched & ~(1 << i) or any(bits & (1 << i) for bits in e.on):
        return
    depth, side, height = rel(v, i)
    limit = 12.2 if allow_edge and level == 0 else 9.0
    if allow_edge and abs(side) >= 9.0 and level == 0:
        # A settled base still overlaps the two pads at an off-center
        # grasp. Check that the open wrist has not started to leave.
        if (
            len(v.history) < 4
            or any(h[2] or norm(h[4] - e.hand[:3, 3]) > 1.7 for h in v.history[-4:])
            or max(abs(v.dq)) > 18.0
            or abs(height) > 6.2
        ):
            return
    if not (13.2 < -depth < 18.5 and abs(side) < limit and -8 < height < 8):
        return
    if abs(bearing(e.hand)) > 0.20 or abs(turn(face_angle(e.rot[i]))) > 0.135:
        return
    status = geom.inspect(e, quiet=False)
    if status.ids[k] != i or status.grid[k] > 5.8:
        return
    low = geom.below[k]
    carrier = TABLE if low < 0 else status.ids[low]
    if carrier < 0 or not e.support(i, carrier) or low >= 0 and not status.valid[low]:
        return
    neighbors = []
    allowed = {"grid", "layer", "row", "gap", "yaw"}
    if set(status.issues[k]) - allowed:
        return
    needed = not status.valid[k]
    for m, j in enumerate(status.ids):
        if j < 0 or m == k:
            continue
        c, h = geom.cells[m]
        if level == h and abs(col - c) == 1:
            if set(status.issues[m]) - {"gap", "row"}:
                return
            if not status.valid[m] and c > col:
                needed = True
            neighbors.append(j)
        elif not status.valid[m]:
            return
    if not needed or len(neighbors) > 1:
        return
    anchor = geom.sites[k].copy()
    if carrier != TABLE:
        anchor[:2] += 0.65 * (e.pos[carrier, :2] - anchor[:2])
    other = neighbors[0] if neighbors else -1
    sign = 0.0
    if other >= 0:
        sign = np.sign(anchor[1] - e.pos[other, 1])
        anchor[1] = e.pos[other, 1] + 28.8 * sign
        if norm(anchor[:2] - geom.sites[k, :2]) > 2.55:
            return
        if carrier != TABLE and norm(anchor[:2] - e.pos[carrier, :2]) > 1.85:
            return
    return carrier, other, sign, anchor, status


def high_error(v, geom, k, i):
    e = v.e
    if (
        v.remaining < 8 * 205
        or e.grip != -1
        or e.touched & ~(1 << i)
        or any(bits & (1 << i) for bits in e.on)
    ):
        return
    depth, side, z = rel(v, i)
    yaw = bearing(e.hand)
    if (
        not 13.0 < -depth < 18.0
        or abs(side) > 9.1
        or not -8.1 < z < 6.0
        or abs(turn(yaw)) > 0.15
        or abs(turn(face_angle(e.rot[i]) - yaw)) > 0.135
    ):
        return
    status = geom.inspect(e, quiet=False)
    if status.ids[k] != i or status.extra or status.grid[k] > 4.85:
        return
    if not status.issues[k] or set(status.issues[k]) - {"layer", "grid"}:
        return
    base = geom.below[k]
    if base < 0 or status.ids[base] < 0 or not e.support(i, status.ids[base]):
        return
    if not 1.6 < status.pair[k] < 4.6:
        return
    for cell, body in enumerate(status.ids):
        if body < 0 or cell == k:
            continue
        if not status.valid[cell] or (
            geom.cells[cell][1] >= geom.cells[k][1] and norm(e.pos[body, :2] - e.pos[i, :2]) < 83.0
        ):
            return
    support = status.ids[base]
    anchor = geom.sites[k].copy()
    anchor[:2] += 0.65 * (e.pos[support, :2] - anchor[:2])
    return support, -1, 0.0, anchor, status
