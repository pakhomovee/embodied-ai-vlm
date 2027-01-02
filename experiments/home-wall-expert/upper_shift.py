"""Recenter a protruding upper cube before pressing its loaded base.

Use the incoming cube as the contact surface. Only one exposed rider is
eligible. A stable base is required throughout this first correction.
"""

import numpy as np

from decision import Decision, move, subject
from motion import norm, rel, target
from scoring import TABLE
from side_press import Stroke
from soft_land import increment


def correction(v, g, s, i, age, yaw):
    d = v.params.dynamics
    if max(d.sigma) < 1 or s.extra or age < 4 or v.recent_hits & ~(1 << i) or v.e.grip != i:
        return
    e = v.e
    for k, b in enumerate(s.ids):
        if b >= 0 or g.below[k] >= 0 or g.p.target[k] != v.params.colors[i]:
            continue
        site = subject(v, g, s, k)
        j, sg = site.neighbor, site.sign
        if j < 0 or site.opposite >= 0 or not e.support(j, TABLE):
            continue
        l = s.ids.index(j)
        above = g.upper[l]
        if len(above) < 2 or s.ids[above[1]] < 0:
            continue
        a = s.ids[above[1]]
        if not e.support(a, j) or any(u & (1 << a) for u in e.on) or not e.clear(a) or not e.clear(j):
            continue
        if any(set(q) - {"empty", "grid", "row", "layer", "gap"} for q in s.issues):
            continue
        base = e.pos[j]
        top = e.pos[a]
        p = e.pos[i]
        if (
            abs(base[0] - top[0]) > 1.5
            or abs(base[0] - site.point[0]) > 1.7
            or not 1.25 < sg * (base[1] - site.point[1]) + 29.0 < 5.0
            or s.margin[above[1]] < 9.0
            or max(s.tilt[j], s.tilt[a]) > 1.8
        ):
            continue
        # Do not drive a coupled row or transfer load into another cube.
        if any(norm(x[:2] - top[:2]) < 44 for n, x in enumerate(e.pos[:8]) if n not in (a, i, j)):
            continue
        err = sg * (top[1] - base[1])
        if not -0.65 < err < 4.6:
            continue
        radius = norm(top[:2] - d.base[:2])
        if radius < 115 or radius > 236:
            continue
        grip = rel(v, i)
        if sg * grip[1] > 2.0 or abs(grip[2]) > 9.5:
            continue
        recent = [
            h[5]
            for h in v.history[-min(age, 86) :]
            if h[3] == i
            and abs(h[5][i, 0] - top[0]) < 3.7
            and abs(h[5][i, 2] - top[2] - 3.8) < 3.0
            and 27.0 < sg * (h[5][i, 1] - h[5][a, 1]) < 37.8
        ]
        peak = max([err] + [sg * (x[a, 1] - x[j, 1]) for x in recent])
        if peak < 1.98 or peak > 4.6:
            continue
        sx = max([norm(base - x[j]) for x in recent], default=0.0)
        # Table friction acts on both bodies. Only let the upper cube
        # break away if the lower interface has a load margin.
        static = 0.45 * d.wood * 0.00981 * v.mass[a]
        floor = 0.225 * (d.wood + d.table) * 0.00981 * (v.mass[j] + v.mass[a])
        if floor < 1.35 * static:
            continue
        outside = target(top, top[2] + 3.8)
        outside[0] = site.point[0] + 0.25
        outside[1] = top[1] + sg * 35.0
        dist = norm(p[:2] - outside[:2])
        force = v.side_loads.get(tuple(sorted((i, a))), 0.0)
        lag = d.delay + (d.servo_ticks + 12.0) / 8.0
        velocity = max(0.0, -sg * e.vel[a, 1] / 30.0)
        gap = sg * (p[1] - top[1]) - 29.0
        if (
            sx > 0.55
            or force > max(0.45, 8 * static)
            or err < 0.72
            or (err < 1.45 and err - velocity * lag < 0.55)
        ):
            if gap >= 3.0 and not force:
                return
            return Decision(
                move(v, outside, yaw, grip, True, 0.10, fine=True),
                "seat",
                i,
                k,
                "unload upper correction",
            )
        if dist > 13.0:
            clear = target(outside, max(top[2] + 49.0, p[2] if p[2] < 125 else 100.0))
            return Decision(
                move(v, clear, yaw, grip, True, 0.43, fine=True),
                "carry",
                i,
                k,
                "clear displaced upper cube",
            )
        if abs(p[0] - outside[0]) > 2.4 or abs(p[2] - outside[2]) > 1.5 or gap > 6.95:
            return Decision(
                move(v, outside, yaw, grip, True, 0.16, fine=True),
                "seat",
                i,
                k,
                "settle opposite protruding upper face",
            )
        step = min(
            0.15,
            0.093 * np.clip(d.wood, 0.70, 1.18) * (d.damping[0] / d.k[0]) ** 0.25,
            max(0.0, err - 0.5) * 0.25,
        )
        if force > 4.0 * static or velocity * lag > err - 0.5:
            step = 0.0
        change = increment(v, i, 0.0, -sg * step)
        if change is None:
            return
        return Decision(
            v.action(v.last + change, True),
            "side_press",
            i,
            k,
            "recenter rider before base",
            stroke=Stroke(
                a, (), (0.0, -sg), err, step, static, lag, force, "advance", mechanism="rider", parent=j
            ),
        )
