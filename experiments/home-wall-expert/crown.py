"""Choose between opposite jaw headings before a high, loaded crossing."""

from dataclasses import dataclass

import numpy as np

from clearance import boxes, closest
from geometry import fk, wrap
from motion import flat_bearing, rel, solve, target, turn
from residual import sag


@dataclass
class Estimate:
    yaw: float
    lean: float
    lateral: float
    angle: float
    clearance: float
    roll: float
    travel: float


def endpoint(d, lo, hi, site, offset, relative, yaw, comp):
    """Predict the cube under a fixed grasp using the same wrist limit as Motion."""
    aim = site.copy()
    angle = yaw
    wrist = min(94.0, hi[3] - comp[3] - 0.8)
    for _ in range(6):
        q, _, slack = solve(d.base, aim, angle, offset, wrist)
        m = fk(d.base, q)
        r = m[:3, :3] @ relative
        axis = np.argmax(abs(r[2]))
        up = r[:, axis] * np.sign(r[2, axis])
        skew = -14.5 * up[:2]
        angle = wrap(angle - turn(flat_bearing(r)))
        aim[:2] = site[:2] - np.clip(skew, -9.0, 9.0) * [0.97, 0.73]
        aim[2] = site[2] + 14.5 * (abs(r[2]).sum() - 1.0) + 0.5
    cmd = q + comp
    margin = min(float(slack), float(np.minimum(hi - cmd, cmd - lo).min()))
    lean = float(np.degrees(np.arccos(np.clip(up[2], 0.0, 1.0))))
    return Estimate(angle, lean, float(skew[1]), float(turn(flat_bearing(r))), margin, float(q[4]), 0.0)


def sweep(v, i, above, offset, relative, heading, comp):
    d = v.params.dynamics
    q, _, slack = solve(d.base, above, heading, offset, min(94.0, v.upper[3] - comp[3] - 0.8))
    if slack < 0.5 or np.min(np.minimum(q + comp - v.lower, v.upper - q - comp)) < 0.25:
        return -1000.0, 0.0
    others = np.delete(v.e.pos, i, axis=0)
    # The wrist can sweep the loaded cube or the camera housing around a
    # column. Check their whole arcs before changing the planned heading.
    low = 1000.0
    jaws = boxes(int(round(v.jaw)))
    for f in np.linspace(0.0, 1.0, 23):
        m = fk(d.base, v.q + f * (q - v.q))
        p = m[:3, 3] + m[:3, :3] @ offset
        extent = np.abs(m[:3, :3] @ relative).sum(1) * 14.5
        measure = float(np.max(np.abs(others - p) - extent - 14.5, axis=1).min())
        hull = closest(m, others, jaws)[0]
        low = min(low, measure, hull)
    return low, abs(float(q[4] - v.q[4]))


def choose(v, i, site, yaw):
    if v.e.grip != i or v.e.opposed_ticks < 16 or v.remaining < 8 * 275:
        return
    d = v.params.dynamics
    relative = v.e.hand[:3, :3].T @ v.e.rot[i]
    offset = rel(v, i)
    comp = sag(v.gravity) - d.bias

    def estimate(heading):
        return endpoint(d, v.lower, v.upper, site, offset, relative, heading, comp)

    original = estimate(yaw)
    # At about 45 degrees a cube can tip onto either face. Below
    # the last five degrees a full wrist reversal is seldom justified.
    if original.lean < 40.0:
        return
    other = estimate(wrap(yaw + np.pi))
    if (
        other.lean > 18.0
        or other.lean > original.lean - 12.0
        or abs(other.lateral) > 2.25
        or other.clearance < 0.25
        or abs(other.angle) > 0.055
    ):
        return
    gap, travel = sweep(v, i, target(site, site[2] + 39.0), offset, relative, other.yaw, comp)
    if gap < 4.0 or travel > 217.0:
        return
    return other.yaw, dict(
        operation="opposite fifth-level grip",
        control=v.i,
        body=i,
        predicted_before=original.lean,
        predicted_after=other.lean,
        shortest_mm=gap,
        roll_deg=travel,
        heading=other.yaw,
    )
