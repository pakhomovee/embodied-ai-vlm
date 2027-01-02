"""Select the reachable side of a loose cube close to the reference."""

import numpy as np

from clearance import boxes, closest
from geometry import face_angle, fk, wrap
from motion import clear_margin, solve, target
from residual import sag


def proposal(v, i, yaw):
    p = v.e.pos[i]
    ref = v.e.pos[8:]
    diff = ref[:, :2] - p[:2]
    k = np.argmin((diff**2).sum(axis=1))
    gap = float(np.linalg.norm(diff[k]))
    if p[2] > 24 or gap >= 81.0 or gap < 1:
        return
    d = v.params.dynamics
    comp = sag(v.gravity) - d.bias
    wrist = min(94.0, v.upper[3] - comp[3] - 0.8)
    # Offset within the pads toward the part of the block facing free
    # space. Keep the fingers parallel to real faces for opposed contact.
    options = []
    original = None
    angle = face_angle(v.e.rot[i])
    unit = diff[k] / gap
    reach = min(9.0, max(4.0, (82.0 - gap) * 0.25))
    for n in range(4):
        a = wrap(angle + n * np.pi / 2.0)
        close = abs(wrap(a - yaw)) < 0.12
        side = np.array([-np.sin(a), np.cos(a)])
        bias = float(np.clip(side @ unit, -1.0, 1.0) * reach)
        free = clear_margin(v.e.pos[:8], v.e.rot[:8], i, a)
        for adjust in (0.0, bias):
            if adjust and abs(adjust) < 1.25:
                continue
            margin = 300.0
            clipped = 0.0
            turn = 0.0
            path = 0.0
            for dz, depth, opening in (
                (0, 16.0, 16),
                (2.0, 24.0, 44),
                (22.0, 25.0, 44),
                (46.0, 25.0, 44),
            ):
                q, _, slack = solve(d.base, target(p, p[2] + dz), a, (-depth, adjust, 1.5), wrist)
                raw = q + comp
                limits = float(np.minimum(raw - v.lower, v.upper - raw).min())
                clipped = max(clipped, 1.0 - limits, 1.0 - slack)
                hand = fk(d.base, q)
                margin = min(margin, closest(hand, ref, boxes(opening))[0])
                turn = max(turn, abs(float(q[4] - v.q[4])))
                path = max(path, abs(float(q[0] - v.q[0])))
            # Once every sampled finger and housing clears the reference,
            # reduce the wrist change and retain more centered pad overlap.
            score = (
                min(margin, 41.0)
                - 0.033 * turn
                - 0.03 * path
                - 0.36 * abs(adjust)
                - min(120.0, 4.0 * clipped)
            )
            score -= min(60.0, 2.0 * max(0.0, 4.0 - free))
            opt = (score, a, adjust, margin)
            options.append(opt)
            if close and not adjust:
                original = opt
    best = max(options)
    if original is None or best[0] < original[0] + 2.5 or best[-1] < original[-1] + 4.0:
        return
    return (
        best[1],
        best[2],
        dict(
            operation="clear reference on pickup",
            body=i,
            control=v.i,
            separation=gap,
            margin_before=original[-1],
            margin_after=best[-1],
            yaw_before=yaw,
            yaw_after=best[1],
            bias=best[2],
        ),
    )
