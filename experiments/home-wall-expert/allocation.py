"""Recompute feasible cells, obstructing bodies and usable grasps from a snapshot."""

from dataclasses import dataclass, replace

import numpy as np

from coupled import pending_gap
from decision import opened, subject
from end_slide import select as end_choice
from face_batch import faces
from geometry import face_angle, wrap
from motion import approaches, bearing, norm, turn
from scoring import TABLE
from side_press import target_base
from staging import riding


@dataclass(frozen=True, slots=True)
class Pickup:
    cell: int
    body: int
    yaw: float
    remove: bool = False
    repair: bool = False
    side: float = 0.0


def obstruction(e, ids, source, site, lateral=0.0):
    if site[2] > 40.0:
        return None
    scores = []
    for j, p in enumerate(e.pos[:8]):
        if j == source or j in ids or abs(p[2] - site[2]) > 23:
            continue
        x, y = p[:2] - site[:2]
        delta = min(abs(y), abs(y + lateral))
        if -42.0 < x < 80.0 and delta < 22.5:
            scores.append((delta + 0.1 * abs(x), j))
    return min(scores)[1] if scores else None


def covering(e, i):
    # A tilted upper cube may touch two supports. Trace all actual
    # supports instead of assuming that each center is directly above it.
    path = []
    for _ in range(7):
        above = [j for j, m in enumerate(e.on[:8]) if m & (1 << i) and e.pos[j, 2] > e.pos[i, 2] + 12.0]
        if not above:
            break
        i = max(above, key=lambda j: e.pos[j, 2])
        path.append(i)
    return path


def first_blocker(v, g, s):
    e = v.e
    for k, i in enumerate(s.ids):
        if i < 0 or s.valid[k] or not e.quiet[i]:
            continue
        chain = covering(e, i)
        if chain or v.params.colors[i] != v.params.target[k]:
            b = chain[-1] if chain else i
            if e.quiet[b]:
                return (s.ids.index(b) if b in s.ids else k, b)
    for i in s.extra:
        chain = covering(e, i)
        b = chain[-1] if chain else i
        k = int(np.linalg.norm(g.sites - e.pos[b], axis=1).argmin())
        if (
            s.ids[k] < 0
            and g.below[k] < 0
            and v.params.colors[b] == v.params.target[k]
            and e.support(b, TABLE)
        ):
            continue
        if e.quiet[b]:
            return k, b
    return None


def available(v, g, s):
    """The next cell must have a valid support and adjoin its row segment."""
    wrong = [k for k, i in enumerate(s.ids) if i >= 0 and not s.valid[k]]
    if wrong:
        for k in wrong:
            i = s.ids[k]
            if i >= 0 and s.issues[k] != ("moving",) and not riding(v.e, i):
                yield k
        return
    for k, (c, z) in enumerate(g.cells):
        if s.ids[k] >= 0:
            continue
        sub = g.below[k]
        if sub >= 0 and not s.valid[sub]:
            continue
        row = [
            j
            for m, (j, h) in enumerate(g.cells)
            if h == z
            and s.valid[m]
            and all(len(v.params.wall[col]) > z for col in range(min(j, c), max(j, c) + 1))
        ]
        if not row or min(abs(j - c) for j in row) == 1:
            yield k


def held_site(v, g, s, i):
    choices = []
    p = v.e.pos[i]
    for k in available(v, g, s):
        c, z = g.cells[k]
        if s.ids[k] >= 0 or g.p.target[k] != v.params.colors[i]:
            continue
        delta = norm(p - g.sites[k])
        choices.append((0 if delta < 17 else 1, z, c, k))
    return subject(v, g, s, min(choices)[-1]) if choices else None


def last_miss(v):
    n = opened(v)
    if n >= len(v.history) - 1:
        return None
    a = len(v.history) - n
    b = a - 1
    while b >= 0 and v.history[b][2]:
        if v.history[b][3] >= 0:
            return None
        b -= 1
    if b < 0 or a - b < 4:
        return None
    h = v.history[b]
    from geometry import fk

    m = fk(v.params.dynamics.base, h[1])
    center = m[:3, 3] - m[:3, 0] * 23
    d = np.linalg.norm(h[5] - center, axis=1)
    return (int(d.argmin()), bearing(m)) if d.min() < 56.0 else None


def avoid_loaded_face(v, s, i, yaw, choices):
    """Avoid sweeping a fully open moving jaw over an installed upper layer."""
    e = v.e
    p = e.pos[i]
    if p[2] > 25.0 or i in s.ids:
        return yaw
    work = [b for b in s.ids if b >= 0 and e.pos[b, 2] > 62.0 and norm(e.pos[b, :2] - p[:2]) < 112.0]
    if not work:
        return yaw
    cost, gap = next(((a, c) for a, b, c in choices if b == yaw), (1.0e4, 100.0))
    if gap >= 23.0:
        return yaw
    target = e.pos[work, :2] - p[:2]
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    # The moving jaw reaches about 55 mm beyond the supply center during
    # the open approach. Check the actual direction toward the high work.
    if not np.any((target @ axis > 38.0) & (abs(target @ np.array([-axis[1], axis[0]])) < 39.0)):
        return yaw
    from motion import carrier_margin

    scores = []
    for candidate, bearing_angle, free in choices:
        # A measured overlap with the moving finger takes priority over
        # an inconvenient wrist rotation. Each alternative still needs
        # free jaw space, a clear carrier, and room inside the joint stops.
        allowance = 525.0 if gap < 2.5 else 240.0
        if free < max(24.0, gap + 6.0) or candidate > cost + allowance:
            continue
        if candidate > cost + 240.0:
            from motion import solve
            from residual import sag

            d = v.params.dynamics
            comp = sag(v.gravity) - d.bias
            possible = True
            for lift in (0.0, 46.0):
                q, _, slack = solve(
                    d.base,
                    p + [0.0, 0.0, lift],
                    bearing_angle,
                    (-21.0, 0.0, 1.0),
                    min(94.0, v.upper[3] - comp[3] - 0.8),
                )
                u = q + comp
                if slack < 0.5 or np.any(u < v.lower + 0.4) or np.any(u > v.upper - 0.4) or q[2] > 56.0:
                    possible = False
                    break
            if not possible:
                continue
        if carrier_margin(v, i, bearing_angle) < 7.5:
            continue
        away = np.array([np.cos(bearing_angle), np.sin(bearing_angle)])
        if (target @ away > 36.0).any():
            continue
        scores.append((candidate - min(free, 50.0) * 2.0, bearing_angle))
    return min(scores)[1] if scores else yaw


def select(v, g, s):
    p = v.params
    e = v.e
    miss = last_miss(v)
    # Compare the supply faces relative to the actual preceding jaw
    # opening, preventing a change of route solely due to the ongoing pan.
    h = opened(v)
    if h < len(v.history):
        baseline = v.history[-1 - h][1][:5]
    else:
        baseline = np.array(p.layout.start[:5]) * p.dynamics.gain + p.dynamics.offset
    frozen = replace(v, q=baseline)
    options = []
    lookup = {}
    noise = max(p.dynamics.sigma)
    if noise > 1.0 and any("grid" in err for err in s.issues):
        corrections = []
        for i in range(8):
            if i in s.ids or e.pos[i, 2] > 21.0 or not e.support(i, TABLE) or not e.quiet[i]:
                continue
            option = target_base(v, g, s, i, 0, before_pick=True)
            if option is None:
                continue
            site, riders, _ = option
            if not riders:
                continue
            a = approaches(frozen, i, site.point, cache=lookup)
            if a[0][2] > 1.0:
                corrections.append((a[0][0], site.k, i, a[0][1], -site.sign * 4.5))
        if corrections:
            _, k, i, yaw, offset = min(corrections)
            return Pickup(k, i, yaw, side=offset)
    for correction in pending_gap(frozen, g, s):
        plan = end_choice(frozen, g, s, {}, correction)
        if plan is not None:
            return Pickup(plan.k, plan.spare, plan.aim, side=plan.grip_y)
    blocked = first_blocker(v, g, s)
    if blocked:
        k, b = blocked
        return Pickup(k, b, turn(face_angle(e.rot[b])), True, b in s.ids)
    cells = tuple(available(v, g, s))
    wanted = {p.target[k] for k in cells}
    eligible = [
        b
        for b, c in enumerate(p.colors)
        if c in wanted
        and e.pos[b, 2] >= 0.0
        and e.quiet[b]
        and (b not in s.ids or s.ids.index(b) in cells)
        and not any(bits & (1 << b) for bits in e.on)
    ]
    if len(eligible) >= 2 or len(eligible) and max(e.pos[:8, 2]) > 60.0:
        lookup.update(faces(frozen, eligible))
    for k in cells:
        c, z = g.cells[k]
        if options and min(a[0] for a in options) < 1000 * z - 600:
            continue
        for b, color in enumerate(p.colors):
            if (
                color != p.target[k]
                or (s.ids[k] >= 0 and s.ids[k] != b)
                or b in s.ids
                and s.ids[k] != b
            ):
                continue
            if not e.quiet[b] or e.pos[b, 2] < 0 or any(mask & (1 << b) for mask in e.on):
                continue
            choices = approaches(frozen, b, g.sites[k], cache=lookup)
            cost, angle, gap = choices[0]
            if miss and miss[0] == b:
                cost, angle, gap = min(
                    (val + 55.0 * (abs(wrap(ang - miss[1])) < 0.5), ang, mar)
                    for val, ang, mar in choices
                )
                cost += 17.0
            if b in s.ids:
                cost -= 500.0
                angle = turn(face_angle(e.rot[b]))
                if noise > 1 and e.pos[b, 2] > 55 and subject(v, g, s, k).neighbor < 0:
                    sides = [val for val in choices if abs(np.cos(val[1])) < 0.51 and val[2] > 0]
                    if sides:
                        angle = sides[0][1]
            if z == 0 and obstruction(e, s.ids, b, g.sites[k]) is not None:
                cost += 620.0
            if b in s.extra:
                cost -= 3500.0
            options.append((cost + 1000 * z + 2 * c, k, b, angle))
    if not options:
        # A displaced loose cube can cover the last reachable occurrence
        # of a color. Free the top first, even if it lies outside the grid.
        blocked = []
        for k in available(v, g, s):
            for j, color in enumerate(p.colors):
                if color != p.target[k] or j in s.ids:
                    continue
                stack = covering(e, j)
                if not stack:
                    continue
                top = stack[-1]
                if not e.quiet[top] or top in s.ids:
                    continue
                candidates = approaches(frozen, top, g.sites[k], cache=lookup)
                blocked.append((candidates[0][0], k, top, candidates[0][1]))
        if not blocked:
            return None
        _, k, b, angle = min(blocked)
        return Pickup(k, b, angle, True)
    _, k, i, a = min(options)
    obstacle = obstruction(e, s.ids, i, g.sites[k])
    if obstacle is not None and e.quiet[obstacle] and not riding(e, obstacle):
        a = approaches(frozen, obstacle, g.sites[k], cache=lookup)[0][1]
        return Pickup(k, obstacle, a, True)
    if i not in s.ids and e.pos[i, 2] < 24.0 and max(e.pos[:8, 2]) > 62.0:
        a = avoid_loaded_face(frozen, s, i, a, approaches(frozen, i, g.sites[k], cache=lookup))
    return Pickup(k, i, a, False, i in s.ids)
