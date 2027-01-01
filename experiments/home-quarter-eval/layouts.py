"""Admission depends on geometry and settled physics only, never the expert's actions."""

from math import cos, pi, radians, sin

import numpy as np

from geometry import face_angle, solve, wrap
from home import Case, World


def jaw_margin(red, green, yaw, green_yaw):
    """Separating distance of the low part of each finger from the non-target cube.
    Bounding envelopes span open approach, closure, and vertical exit.
    """
    if green is None:
        return 200.0
    x, y = green[:2] - red[:2]
    a, b = x * cos(yaw) + y * sin(yaw), -x * sin(yaw) + y * cos(yaw)
    c, s = cos(green_yaw - yaw), sin(green_yaw - yaw)
    r = 14.5 * (abs(c) + abs(s))

    def gap(mid, hw, hh):
        d = a - mid
        return max(
            abs(d) - hw - r,
            abs(b) - hh - r,
            abs(d * c + b * s) - abs(c) * hw - abs(s) * hh - 14.5,
            abs(b * c - d * s) - abs(s) * hw - abs(c) * hh - 14.5,
        )

    return min(gap(-23.5, 10, 8), gap(37, 24, 8.5))


def paths(base, lower, upper, red, yaw, green=None, gyaw=0.0):
    for k in range(4):
        bearing = wrap(yaw + k * pi / 2)
        if jaw_margin(red, green, bearing, gyaw) < 0.25:
            continue
        targets = [
            (red, 60.0, 19.5),
            (red, 36.0, 19.5),
            (red, 16.0, 19.5),
            (red, 16.0, 14.7),
            (red, 35.0, 14.7),
            (red, 55.0, 14.7),
            (red, 70.0, 14.7),
        ]
        if green is not None:
            for f in (0.25, 0.5, 0.75, 1.0):
                targets.append(((1 - f) * red + f * green, 70.0, 14.7))
            targets.extend([(green, 55.0, 14.7), (green, 45.0, 14.7), (green, 65.0, 18.0)])
        prev = None
        for p, h, d in targets:
            point = np.array([p[0], p[1], h])
            q, t, slack = solve(base, point, bearing, d, 0, 1.0, upper[3] - 0.3)
            if (
                slack < 0
                or t > radians(18)
                or (q < lower).any()
                or (q > upper).any()
                or prev is not None
                and abs(q[4] - prev[4]) > 90
            ):
                break
            prev = q
        else:
            yield bearing


def check_world(w):
    u = w.setup
    if np.any(u.start[:5] < u.lower) or np.any(u.start[:5] > u.upper):
        return "reset outside joint bounds"
    for block, (_, x, y, _) in zip([w.red, w.green], w.blocks):
        if (
            np.linalg.norm(block.pose.p[:2] * 1000 - [x, y]) > 0.5
            or not block.quiet()
            or abs(block.low()) > 0.0001
        ):
            return "unsettled or displaced"
    if (
        not w.e.red_clear
        or not w.e.red_table
        or w.e.hand_table
        or (w.green and not (w.e.green_clear and w.e.green_table))
    ):
        return "reset contact"
    v = w.view()
    red = v.red[:3, 3]
    green = v.green[:3, 3] if w.green else None
    if (
        next(
            paths(
                u.base,
                u.lower,
                u.upper,
                red,
                face_angle(v.red[:3, :3]),
                green,
                face_angle(v.green[:3, :3]) if w.green else 0.0,
            ),
            None,
        )
        is None
    ):
        return "no continuous IK and jaw-clearance witness"
    return None


if __name__ == "__main__":
    for task in ("lift", "stack"):
        for i in range(5):
            w = World(Case(task, 0, fixed=i))
            print(task, i, check_world(w))
