"""Select a transverse approach when stock lies close to the arm mounting plate."""

import numpy as np

from geometry import face_angle, ik, wrap
from motion import clear_margin, norm, target
from residual import sag


def crosswise(v, i):
    d = v.params.dynamics
    p = v.e.pos[i]
    vec = p[:2] - d.base[:2]
    radius = norm(vec)
    if p[2] > 23.0 or not 46.0 < radius < 100.0:
        return
    normal = vec / radius
    comp = sag(v.gravity) - d.bias
    choices = []
    for quarter in range(4):
        angle = wrap(face_angle(v.e.rot[i]) + quarter * np.pi / 2.0)
        direction = np.array([np.cos(angle), np.sin(angle)])
        across = abs(direction @ normal)
        if across > 0.77:
            continue
        space = clear_margin(v.e.pos, v.e.rot, i, angle, depth=21.0)
        if space < 1.0:
            continue
        for tilt in (-23.0, -28.0, -32.0, -36.0, -40.0):
            pitch = np.deg2rad(tilt)
            reserve = 1.0e4
            for h, depth, bias in ((0.0, 16.0, 0.0), (0.0, 22.0, 1.0), (10.0, 22.0, 1.0)):
                q, reach = ik(d.base, target(p, p[2] + h), angle, depth, 0.0, bias, pitch)
                u = q + comp
                reserve = min(
                    reserve, reach, 56.5 - q[2], float(np.minimum(u - v.lower, v.upper - u).min())
                )
                if reserve < 0.5:
                    break
            if reserve < 0.5:
                continue
            cost = (
                across * 45.0
                + 0.11 * abs(q[4] - v.q[4])
                + 0.43 * abs(tilt)
                - min(5.0, reserve)
                - 0.025 * min(22.0, space)
            )
            choices.append((cost, angle, pitch))
            break
    if choices:
        return min(choices)[1:]


def top_pitch(v, p, yaw, depth, side):
    """Avoid a folded elbow trapped against the wrist during a fifth-level pickup.

    The nominal elbow joint limit alone does not describe the self-contact
    envelope. Prefer the outward tilt when there is room to descend. Recheck
    the endpoint with progressively straighter approaches before moving.
    """
    d = v.params.dynamics
    for angle in (15.0, 10.0, 5.0, 0.0, -5.0, -10.0, -15.0):
        pitch = np.radians(angle)
        q, slack = ik(d.base, p, yaw, depth, side, 3.0, pitch)
        if q[2] <= 55.0 and slack >= 1.0 and q[3] <= min(93.0, v.upper[3] + d.bias[3] - 0.8):
            return pitch
    return 0.0
