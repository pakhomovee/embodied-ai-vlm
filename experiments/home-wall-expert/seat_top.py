"""Restore a missing load path in an otherwise complete and aligned column."""

import numpy as np

from decision import Decision, move
from geometry import fk
from motion import norm, target
from residual import sag
from soft_land import AXES

# Point of the fixed jaw that faces down for an outward pitched wrist.
TIP = (4.70, 0.44, 5.70)


def roof(v, g, s):
    if v.close or v.e.grip != -1 or v.jaw < 38.0 or max(v.params.dynamics.sigma) >= 1.0:
        return
    if s.extra or -1 in s.ids or max(s.tilt) > 1.0:
        return
    missing = [k for k, issues in enumerate(s.issues) if issues]
    if len(missing) != 1:
        return
    k = missing[0]
    if s.issues[k] != ("support",) or g.below[k] < 0:
        return
    e = v.e
    low = s.ids[g.below[k]]
    if abs(e.pos[s.ids[k], 2] - e.pos[low, 2] - 29.0) > 0.20:
        return
    upper = g.upper[k][-1]
    body = s.ids[upper]
    x = e.pos[body]
    if x[2] < 90.0 or x[2] + 2.0 < np.max(e.pos[:8, 2]) or x[0] > 264.0:
        return
    if np.min(e.pos[8:, 0]) - x[0] < 106.0 or abs(x[1]) > 78:
        return
    return upper, body


def step_down(v, amount):
    """Small vertical increment at constant tool pitch and heading."""
    d = v.params.dynamics
    q = v.last + d.bias - sag(v.gravity)

    def point(at):
        m = fk(d.base, at)
        return m[:3, 3] + m[:3, :3] @ TIP

    jac = np.stack([(point(q + 0.08 * b) - point(q - 0.08 * b)) / 0.16 for b in AXES], axis=1)
    if not np.isfinite(jac).all() or np.linalg.cond(jac) > 130.0:
        return
    dq = np.linalg.solve(jac, [0.0, 0.0, -amount]) @ AXES
    return v.action(v.last + dq * min(1.0, 0.11 / max(0.01, max(abs(dq)))), False)


def reseat(v, g, s):
    candidate = roof(v, g, s)
    if candidate is None:
        return
    k, i = candidate
    e = v.e
    d = v.params.dynamics
    x = e.pos[i]
    z = x[2] + 14.5
    hull = v.grip_hulls[0]
    fixed = hull @ e.hand[:3, :3].T + e.hand[:3, 3]
    point = fixed[fixed[:, 2].argmin()]
    xy = norm(point[:2] - x[:2])
    gap = point[2] - z
    # Do not probe from a grasp or from inside the pickup corridor.
    if gap < -2.0 or (xy > 12.0 and gap < 6.0):
        return

    def approach(height, speed):
        return move(v, target(x, z + height), 0.0, TIP, False, speed, fine=True)

    # Opening, contact and evidence of support are simulator events.
    # A probe is never inferred from a stored phase or attempt counter.
    if any(r[3] >= 0 for r in v.history[-40:]):
        return Decision(
            v.action(v.last, False), "inspect", i, k, "allow the load path to settle", check=(i, k, s)
        )
    if (
        v.recent_hits
        or v.recent_table
        or not e.settled(s.ids, v.tol.settle)
        or any(r[6] & (1 << i) for r in v.history[-18:])
    ):
        return Decision(
            approach(21.0, 0.24), "withdraw", i, k, "unload exposed top after measured contact"
        )
    if xy > 4.0 or gap > 14.0:
        return Decision(approach(11.0, 0.25), "reseat", i, k, "center open fixed pad above top")
    if gap > 3.8:
        return Decision(approach(2.6, 0.065), "reseat", i, k, "slow approach over exposed top")
    window = v.history[-(d.delay + 5) :]
    queued = np.ptp([r[0] for r in window], axis=0).max() if window else 0.0
    if max(abs(v.dq)) > 7 or queued > 1.15:
        return Decision(v.action(v.last, False), "reseat", i, k, "wait for descending commands")
    lag = d.delay + (d.servo_ticks + 12.0) / 8.0
    rate = min(0.108, 0.34 / lag, 0.25 * max(gap, 0.0))
    cmd = step_down(v, rate)
    if cmd is None:
        return
    return Decision(
        cmd,
        "reseat",
        i,
        k,
        "settle through exposed upper face",
        report=(dict(operation="seat top", control=v.i, body=i, gap=gap, offset=xy, advance=rate),),
    )
