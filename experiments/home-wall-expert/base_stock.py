"""Recover a loose body resting against the stationary side of the robot.

The task exposes arm-to-body contacts during a grasp and at the base.
Use observed duration, height, distance from the tool and radial clearance
to separate a stationary obstruction from an ongoing pickup or a brush.
"""

from dataclasses import dataclass

import numpy as np

from geometry import face_angle, ik, wrap
from motion import clear_margin, norm, sag, target
from scoring import TABLE


@dataclass(frozen=True)
class Rescue:
    body: int
    yaw: float
    tip: float
    radius: float
    attempt: int


def braced(v, i):
    e = v.e
    bit = 1 << i
    if (
        len(v.history) < 14
        or e.grip != -1
        or not e.touched & bit
        or not e.quiet[i]
        or not e.support(i, TABLE)
        or e.close_by[i] < 45.0
        or any(x & bit for x in e.on)
        or not 42.0 < norm(e.pos[i, :2] - v.params.dynamics.base[:2]) < 90.0
        or not (12.0 < e.pos[i, 2] < 17.0)
    ):
        return False
    return all(h[6] & bit and h[3] != i and norm(h[5][i] - e.pos[i]) < 0.75 for h in v.history[-14:])


def candidate(v, g, status, attempts):
    e = v.e
    if e.grip != -1 or not e.touched or v.remaining < 240 * 9:
        return
    d = v.params.dynamics
    for i in range(8):
        count = attempts.get(i, 0)
        if i in status.ids or count >= 3 or not braced(v, i):
            continue
        p = e.pos[i]
        if np.min(np.linalg.norm(g.sites - p, axis=1)) < 70:
            continue
        radial = p[:2] - d.base[:2]
        radius = norm(radial)
        axis = radial / radius
        # Prefer a crosswise pinch. A radial approach can send the
        # fixed pad between the cube and the robot's own mounting plate.
        choices = []
        for j in range(4):
            yaw = wrap(face_angle(e.rot[i]) + j * np.pi / 2)
            toward = np.array([np.cos(yaw), np.sin(yaw)])
            along = abs(axis @ toward)
            if along > 0.83 or clear_margin(e.pos, e.rot, i, yaw) < 2:
                continue
            for degrees in (-18.0, -26.0, -32.0):
                tip = np.radians(degrees)
                bad = False
                travel = 0.0
                for dz in (0.0, 19.0):
                    q, slack = ik(d.base, target(p, p[2] + dz), yaw, 20.0, 0.0, 2.0, tip)
                    u = q + sag(v.gravity) - d.bias
                    if slack < 1 or min(np.minimum(u - v.lower, v.upper - u)) < 1.3:
                        bad = True
                        break
                    travel += abs(q[4] - v.q[4]) + 0.6 * abs(q[0] - v.q[0])
                if bad:
                    continue
                choices.append((90.0 * along + 0.09 * travel - 0.34 * degrees, yaw, tip))
                break
        if choices:
            _, yaw, tip = sorted(choices)[count % len(choices)]
            return Rescue(i, yaw, tip, radius, count)
