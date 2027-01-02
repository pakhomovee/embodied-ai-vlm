"""Short, measured corrections through the face of an incoming base cube."""

from dataclasses import dataclass

import numpy as np

from clearance import part_margin
from column import grip_cloud
from decision import Decision, move, subject
from geometry import fk
from motion import norm, rel, solve, target
from residual import sag
from revision import UPPER_REPAIR
from scoring import TABLE, face_gap, pose_angles


@dataclass(frozen=True, slots=True)
class Stroke:
    body: int
    riders: tuple
    axis: tuple
    distance: float
    increment: float
    static_force: float
    lag: float
    contact: float
    reason: str
    mechanism: str = "side"
    parent: int = TABLE


def target_base(v, g, s, i, duration, *, before_pick=False):
    """Is there a correctable base intruding into the next available cell?"""
    if max(v.params.dynamics.sigma) < 1 or s.extra or (v.e.grip != i and not before_pick):
        return
    e = v.e
    best = None
    travel_limit, depth_limit, peak_limit = (7.5, 2.7, 7.5) if UPPER_REPAIR else (5.95, 2.1, 6.0)
    rider_limit = v.tol.layer if UPPER_REPAIR else 1.95
    for k, (c, z) in enumerate(g.cells):
        if z or s.ids[k] >= 0 or g.p.target[k] != v.params.colors[i]:
            continue
        site = subject(v, g, s, k)
        j, sg = site.neighbor, site.sign
        if j < 0 or site.opposite >= 0 or not e.support(j, TABLE) or not e.clear(j):
            continue
        err = sg * (e.pos[j, 1] - site.point[1]) + 29.0
        if not -0.85 < err < travel_limit or abs(e.pos[j, 0] - site.point[0]) > depth_limit:
            continue
        # A successful stroke can already have moved the body inside
        # tolerance. Infer that approach from the held trajectory and
        # the measured motion, so braking is still considered.
        window = v.history[-min(92, duration) :] if duration else ()
        relevant = [
            h
            for h in window
            if h[3] == i and h[5][i, 2] < 22.0 and norm(h[5][i, :2] - site.point[:2]) < 14.0
        ]
        peak = max([err] + [sg * (h[5][j, 1] - site.point[1]) + 29.0 for h in relevant])
        if peak < 1.25 and not (peak > 0.65 and v.side_loads.get(tuple(sorted((i, j))), 0) > 0.0):
            continue
        if peak >= peak_limit:
            continue
        riders = tuple(a for a in s.ids if a >= 0 and e.support(a, j))
        if len(riders) > 1:
            continue
        if any(
            not e.clear(a)
            or norm(e.pos[a, :2] - e.pos[j, :2]) > rider_limit
            or any(bits & (1 << a) for bits in e.on)
            for a in riders
        ):
            continue
        # A second column behind the displaced base must not be pushed
        # as an unplanned part of the same stroke.
        if any(norm(e.pos[b, :2] - e.pos[j, :2]) < 40 for b in range(8) if b not in (i, j, *riders)):
            continue
        # A lightly yawed, isolated base can turn as its side is
        # pressed. Heading still has to pass the normal placement check.
        allowed = {"empty", "grid", "row", "gap"}
        if UPPER_REPAIR and not riders and abs(s.yaw[j]) <= v.tol.yaw + 1.5:
            allowed.add("yaw")
        if UPPER_REPAIR and riders and (peak >= 6.0 or abs(e.pos[j, 0] - site.point[0]) > 2.1):
            continue
        if any(
            set(q) - allowed or (q and s.ids[t] >= 0 and s.ids[t] not in (j, *riders))
            for t, q in enumerate(s.issues)
        ):
            continue
        if max(pose_angles(e.rot[[j, *riders]])[0]) > 2.6:
            continue
        score = norm(e.pos[i, :2] - site.point[:2])
        if best is None or score < best[0]:
            best = (score, site, riders, peak)
    return best[1:] if best else None


def overlap_risk(v, i, aim, yaw):
    """Check the swept gripper at an off-center load beside a rider."""
    site, riders, _ = aim
    if not riders:
        return False
    e = v.e
    off = rel(v, i)
    if site.sign * off[1] < 2.4:
        return False
    d = v.params.dynamics
    hull = grip_cloud(v)
    other = [site.neighbor, *riders]
    peer = e.pos[site.neighbor]
    limit = min(94.0, v.upper[3] - sag(v.gravity)[3] + d.bias[3] - 0.8)
    for height, gap in ((19.0, 4.0), (15.5, 3.0), (15.2, 0.15)):
        goal = target(site.point, height)
        goal[1] = peer[1] + site.sign * (29.0 + gap)
        q, _, _ = solve(d.base, goal, yaw, off, limit)
        hand = fk(d.base, q)
        vertices = hull @ hand[:3, :3].T + hand[:3, 3]
        if part_margin(vertices, v.hull_starts, e.pos[other], e.rot[other]) < 0.9:
            return True
    return False


def correct(v, g, i, aim, yaw):
    """Single-control strategy. Only measured geometry and contacts persist."""
    site, riders, peak = aim
    e = v.e
    k, j, sg = site.k, site.neighbor, site.sign
    off = rel(v, i)
    d = v.params.dynamics
    p = e.pos[i]
    peer = e.pos[j]
    goal = site.point
    along = sg * (p[1] - peer[1]) - 29.0
    left = sg * (peer[1] - goal[1]) + 29.0
    dx = p[0] - goal[0]
    extra = 14.5 * (np.abs(e.rot[i, 2]).sum() - 1.0)
    height = p[2] - goal[2] - extra
    force = v.side_loads.get(tuple(sorted((i, j))), 0.0)
    mu = 0.225 * (d.wood + d.table)
    static = 0.00981 * mu * sum(v.mass[[j, *riders]])
    lag = d.delay + (d.servo_ticks + 12.0) / 8.0
    speed = (
        0.155
        * np.clip((mu / 0.45) * (d.damping[0] / d.k[0]) ** 0.25, 0.65, 1.2)
        / np.sqrt(1 + len(riders))
    )
    outside = target(goal, 16.0 + extra)
    outside[1] = peer[1] + sg * 33.0
    outside[0] += 0.38
    if height > 9.0:
        return Decision(
            move(v, outside, yaw, off, True, 0.16, fine=True),
            "lower",
            i,
            k,
            "align outside shifted neighbor",
        )
    # Use two geometric bands. A fraction of a millimetre of movement
    # at the edge of the entry band must not trigger a fresh descent.
    entered = any(
        h[3] == i
        and h[2]
        and abs(h[5][i, 0] - goal[0]) <= 1.45
        and h[5][i, 2] - goal[2] - extra <= 1.6
        and -0.7 < sg * (h[5][i, 1] - h[5][j, 1]) - 29.0 < 5.0
        for h in v.history[-min(60, max(1, e.opposed_ticks // 8)) :]
    )
    aligned = (
        height <= (1.96 if entered else 1.6)
        and abs(dx) <= (2.12 if entered else 1.45)
        and along <= (5.85 if entered else 5.0)
    )
    if not aligned:
        outside[2] = goal[2] + extra + 0.22
        return Decision(
            move(v, outside, yaw, off, True, 0.11, fine=True),
            "seat",
            i,
            k,
            "settle before side contact",
        )
    prev = v.history[-2][5][j] if len(v.history) >= 2 else peer
    predicted = max(0.0, sg * (prev[1] - peer[1])) * lag
    gap = face_gap(e.pos, e.rot, i, j)
    if left < 0.4 or (left < 1 and left - predicted < 0.25) or force > max(0.85, 14 * static):
        if abs(gap) < 0.65 and abs(left) < 2.4:
            return Decision(
                v.action(v.last, False), "release", i, k, "unload after measured correction"
            )
        return
    if v.recent_hits & ~(1 << i) or e.opposed_ticks < 16 or not e.support(j, TABLE):
        return
    if any(not (v.recent_support[b] & (1 << j)) for b in riders):
        return
    if peak - left > 0.15 and (force > 3.8 * static or predicted > left):
        step = 0.0
    else:
        step = min(0.5, speed, left * 0.25)
    if along < -1.25 or abs(height) > 2.0:
        return
    radius = max(100.0, p[0] - d.base[0])
    q = v.last.copy()
    q[[0, 4]] += sg * float(np.degrees(step / radius))
    return Decision(
        v.action(q, True),
        "side_press",
        i,
        k,
        "measure neighbor and riders",
        stroke=Stroke(j, riders, (0.0, -sg), left, step, static, lag, force, "advance"),
    )
