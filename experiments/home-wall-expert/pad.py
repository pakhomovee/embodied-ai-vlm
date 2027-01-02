"""Stateless correction with a single physical pad on a supported face.

The incoming decision never consumes a previous decision. When there has
been contact we recover its geometry from the recorded body centers, hand
measurements, close intent and contact bits in the simulator snapshot.
"""

from dataclasses import dataclass, replace

import numpy as np

from decision import Decision, move, protect
from geometry import fk, wrap
from motion import bearing, norm, target
from nudge import Nudge, choose_push, row_press, upper_row_press
from residual import sag
from scoring import pose_angles
from soft_land import AXES


@dataclass(frozen=True, slots=True)
class Tap:
    body: int
    axis: tuple
    kind: str
    method: str
    loaded: tuple
    parent: int | None
    planned: float
    state: str
    static_force: float
    lag: float
    spread: tuple
    increment: float
    reason: str
    braking: float


def geometry(v, g, s):
    if not any(set(q) & {"gap", "grid", "layer", "row"} for q in s.issues):
        return
    # If two aligned layers have moved together, prefer the base. An
    # upper-only correction would move the top away from its support.
    block = {}
    for k, b in enumerate(s.ids):
        if b < 0 or g.below[k] < 0:
            continue
        low = g.below[k]
        if s.ids[low] < 0 or not s.issues[low] or s.pair[k] > 1.65:
            continue
        for axis in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            block[b, axis] = 2
    proposal = choose_push(v, g, s, block) if block else None
    if proposal is None:
        proposal = upper_row_press(v, g, s, {}) or row_press(v, g, s, {}) or choose_push(v, g, s, {})
    if proposal is None:
        return
    _, k, push = proposal
    # This use of the fixture's geometric model is limited to its
    # lifetime within the query. No advance() or state transitions.
    plan = Nudge(v, push)
    if plan.safe:
        return k, plan


def recent_contact(v, g, s):
    """Find the latest cluster of contacts with any occupied wall body."""
    mask = sum(1 << b for b in s.ids if b >= 0)
    if not mask:
        return
    h = v.history
    when = None
    hits = v.recent_hits & mask
    if hits:
        when = len(h) - 1
    for k in range(len(h) - 1, max(-1, len(h) - 82), -1):
        if h[k][3] >= 0:
            break
        if h[k][6] & mask:
            if when is not None and when - k > 12:
                break
            hits |= h[k][6] & mask
            when = k
    if when is None or when < 3:
        return
    before = h[when - 1]
    # An unloaded face correction uses a fixed jaw intent throughout
    # engagement and withdrawal. A new close or open command separates
    # it from any subsequent pickup, even within the same time window.
    if any(sample[2] != before[2] for sample in h[when:]):
        return
    # Only start from physically quiescent work, never a falling cube.
    if before[6] & mask or before[3] >= 0:
        return
    steady = np.linalg.norm(before[5] - h[when - 3][5], axis=1) < 0.33
    if not steady.all():
        return
    pos = v.e.pos.copy()
    pos[:8] = before[5]
    old = replace(v.e, pos=pos, touched=before[6], quiet=np.r_[steady, v.e.quiet[8:]])
    initial = g.inspect(old, quiet=False)
    if initial.ids != s.ids:
        return
    intent = geometry(replace(v, e=old), g, initial)
    if not intent:
        return
    k, plan = intent
    if not hits & (1 << plan.i):
        return
    m = fk(v.params.dynamics.base, before[1])
    touch = m[:3, 3] + m[:3, :3] @ plan.tip
    if (
        norm(touch - plan.face) > 16.0
        or abs(wrap(bearing(m) - plan.yaw)) > 0.30
        or before[2] != plan.outer
    ):
        return
    # Once the tool has risen away from this face the next decision
    # uses the newly observed geometry. A past touch cannot reopen an
    # already completed correction.
    top = max(plan.ceiling, max(plan.original[[plan.i] + plan.near, 2]) + 49.0)
    tip = plan.tip
    if len(h) - when > 5:
        present = v.e.hand[:3, 3] + v.e.hand[:3, :3] @ tip
        if norm(present[:2] - plan.face[:2]) > 37.0:
            return
        # After a clear rise, descending again at another station
        # cannot reactivate a contact with the old face.
        limit = top - 10.0
        clearance = limit - float(m[2, :3] @ tip)
        if any(rec[4][2] > clearance and not rec[6] for rec in h[when + 4 : -1]):
            return
        if present[2] > limit and not v.recent_hits and v.e.settled(s.ids, v.tol.settle):
            return
    return k, plan, when


def outboard(v, p):
    return (
        p.outer
        and not p.high
        and not p.near
        and abs(p.u[1]) > 0.95
        and abs(p.face[1] - v.params.dynamics.base[1]) > 102.0
    )


def pad_step(v, p, rate, tip_position):
    """Translate the requested contact point while keeping pitch and roll."""
    d = v.params.dynamics
    if outboard(v, p):
        # For a lateral stroke at a long reach the elbow and shoulder
        # can line up nearly straight. Turn along a short arc with
        # constant height and cancel the change of yaw at the wrist.
        radius = max(105.0, tip_position[0] - d.base[0])
        dq = -p.u[1] * np.degrees(rate / radius)
        cmd = v.last.copy()
        cmd[[0, 4]] += dq
        return v.action(cmd, p.outer)
    # FK is evaluated at the last absolute command, so quantization or
    # a constant tracking offset cannot repeatedly cancel the same step.
    q = v.last + d.bias - sag(v.gravity)

    def point(x):
        m = fk(d.base, x)
        return m[:3, 3] + m[:3, :3] @ p.tip

    a = np.stack([(point(q + 0.10 * u) - point(q - 0.10 * u)) / 0.2 for u in AXES], axis=1)
    if not np.isfinite(a).all() or np.linalg.cond(a) > 220:
        return v.action(v.last, p.outer)
    delta = np.r_[p.u * rate, 0.0]
    # At free approach the pad may need to settle vertically as well.
    # Correct at most .05 mm crosswise during each command.
    across = p.u[::-1]
    delta[:2] += across * np.clip(0.05 * ((p.face[:2] - tip_position[:2]) @ across), -0.05, 0.05)
    delta[2] = np.clip(0.05 * (p.face[2] - tip_position[2]), -0.05, 0.05)
    dq = np.linalg.solve(a, delta) @ AXES
    return v.action(v.last + dq * min(1.0, 0.23 / max(0.01, float(np.max(abs(dq))))), p.outer)


def closing_on_cube(v):
    """Protect a live closing motion from a conflicting single-pad approach.

    Closing in free space is occasionally necessary to present the back
    of a pad. Distinguish that case using the measured pose just before
    closure, even if the cube has started sliding in the meantime.
    """
    if not v.close:
        return False
    h = next((r for r in reversed(v.history[-19:]) if not r[2]), None)
    if h is None:
        return False
    pose = fk(v.params.dynamics.base, h[1])
    p = (h[5] - pose[:3, 3]) @ pose[:3, :3]
    inside = (p[:, 0] > -53.0) & (p[:, 0] < -4.0)
    return bool(np.any(inside & (np.abs(p[:, 1]) < 20.0) & (np.abs(p[:, 2]) < 20.0)))


def displaced(v, g, s):
    if v.e.grip != -1 or v.recent_opposition or max(v.params.dynamics.sigma) >= 1:
        return
    if any(h[3] >= 0 for h in v.history[-40:]) or closing_on_cube(v):
        return
    contact = recent_contact(v, g, s)
    if contact:
        k, p, start = contact
    else:
        option = geometry(v, g, s)
        if not option:
            return
        k, p = option
        start = None
        # Do not change the jaw intent in a pickup corridor. Stopping
        # the gripper above an occupied cell can otherwise pinch it.
        if p.outer and not v.close and (min(v.e.close_by[:8]) < 50.0 or v.recent_hits):
            return
        if not p.outer and v.close and min(v.e.close_by[:8]) < 40.0:
            return
        if not v.e.settled(s.ids, v.tol.settle):
            return
    e = v.e
    d = v.params.dynamics
    i = p.i
    xyz = e.hand[:3, 3] + e.hand[:3, :3] @ p.tip
    u = p.u
    delta = e.pos[i] - p.p
    amount = float(delta[:2] @ u)
    remaining = p.distance - amount
    actual = float((xyz[:2] - p.face[:2]) @ u)
    velocity = max(0.0, float(e.vel[i, :2] @ u))
    energy = min(0.48, velocity**2 / (2.0 * 9810 * p.mu_dynamic))
    stop = energy + p.lag * p.speed * (0.57 if p.outer else 1.12 if p.near else 1.18)
    if p.near and not p.outer and not p.straddle:
        stop += min(0.85, p.speed * p.lag * 0.5 * np.sqrt(0.45 / p.contact_mu), 0.38 * p.distance)
    if p.outer and p.high and p.u[0] < -0.9 and p.support is not None:
        stop += min(0.66, max(0.0, p.distance - 1.0) * 0.40)
    phase = "nudge"

    def act(cmd, part, why, step=0.0):
        detail = Tap(
            i,
            tuple(u),
            p.push.label,
            p.push.kind,
            tuple(p.near),
            p.support,
            p.distance,
            part,
            p.static_N,
            p.lag,
            tuple(p.spread),
            step,
            why,
            stop,
        )
        return Decision(cmd, phase, i, k, why, pad=detail)

    top = max(p.ceiling, max(p.original[[i] + p.near, 2]) + 49.0)
    peak = float(max(v.pad_peak[i]) * 240.0)
    driver = fk(d.base, v.last + d.bias - sag(v.gravity))
    aim = driver[:3, 3] + driver[:3, :3] @ p.tip
    command = float((aim[:2] - p.face[:2]) @ u)
    # A knock, dangerous tilt or unexpected support motion always takes
    # precedence over the remaining desired stroke.
    reason = None
    if v.recent_hits & ~(1 << i) or e.touched & ~(1 << i) or v.recent_table or peak > p.threshold:
        reason = "contact guard"
    if (
        max(pose_angles(e.rot[[i] + p.near])[0]) > 3.5
        or abs(delta[2]) > 1.1
        or abs(delta[:2] @ u[::-1]) > 1.6
    ):
        reason = "tilt or cross motion"
    if p.support is not None and norm(e.pos[p.support] - p.original[p.support]) > 0.8:
        reason = "support drift"
    if any(norm(e.pos[j] - p.original[j] - delta) > 1.15 for j in p.near):
        reason = "rider drift"
    if start is not None:
        if remaining <= stop + 0.035 or remaining < 0.08:
            reason = "brake"
        if len(v.history) - start > 65:
            reason = "contact duration"
        # Retreat once the issuing arm is already opening the gap.
        if amount > 0.12 and command < actual - 1.6:
            reason = "retreat"
    if reason:
        leave = p.face.copy()
        retract = 3.8 if p.straddle else 8.0
        leave[:2] += u * (min(amount, p.distance) - retract)
        if p.inset is not None:
            leave[0] = min(leave[0], p.first[0] - 0.3)
        gap = min(
            float((e.pos[j, :2] - xyz[:2]) @ u - 14.5 * abs(u @ e.rot[j, :2]).sum())
            for j in [i] + p.near
        )
        # The outer pad has a nonzero offset from the hand frame.
        clear = (
            actual < amount - (1.6 if p.near else 3.0)
            and not v.recent_hits
            and (not p.near or gap > 1.4)
        )
        if clear or xyz[2] > p.face[2] + 12.0:
            if xyz[2] > top - 8.0 and not v.recent_hits and e.settled(s.ids, v.tol.settle):
                if p.outer and e.hand[0, 3] > 250 and e.hand[2, 3] < 194:
                    return Decision(
                        v.action(v.last, True),
                        "finish" if s.complete else "withdraw",
                        i,
                        k,
                        "clear after closed pad",
                        check=(i, k, s),
                    )
                return Decision(
                    protect(v),
                    "finish" if s.complete else "inspect",
                    i,
                    k,
                    "verify unloaded push",
                    check=(i, k, s),
                )
            leave[2] = min(top, xyz[2] + 11.0 if p.near else top)
            return act(
                move(v, leave, p.yaw, p.tip, p.outer, 0.20 if p.near else 0.43, fine=True),
                "leave",
                reason,
            )
        return act(
            move(v, leave, p.yaw, p.tip, p.outer, 0.13 if p.near else 0.18, fine=True), "brake", reason
        )
    horizontal = norm(xyz[:2] - p.first[:2])
    pitch = abs(wrap(bearing(e.hand) - p.yaw))
    # Arrival is determined by pad position and the commanded path.
    if start is None and (pitch > 0.22 or horizontal > 11 and xyz[2] > p.face[2] + 7 or actual < -19.0):
        return act(
            move(v, target(p.first, top), p.yaw, p.tip, p.outer, 0.58, fine=True),
            "above",
            "approach correction face",
        )
    transverse = abs((xyz[:2] - p.face[:2]) @ u[::-1])
    # The pan arc moves X by about ΔY times the radial slope. Admit
    # that small lateral component while it remains on the contact face.
    arc = outboard(v, p) and actual > -11.0 and pitch < 0.12 and v.jaw < 15.0
    if start is None and (
        abs(xyz[2] - p.first[2]) > (3.1 if arc else 1.8)
        or transverse > (9.5 if arc else 2.5)
        or actual < -16.5
    ):
        goal = p.first.copy()
        if p.near and not p.straddle or p.inset is not None:
            goal[2] = max(p.first[2], xyz[2] - 9.0)
        return act(
            move(v, goal, p.yaw, p.tip, p.outer, 0.15 if p.near or p.high else 0.25, fine=True),
            "lower",
            "clear approach to side",
        )
    rate = min(0.34 if actual < -3.0 else p.speed, 0.5, max(0.0, remaining * 0.25))
    if p.high and p.outer and p.u[0] < -0.9:
        rate = min(rate, p.speed if actual > -5.2 else 0.13)
    if peak > 3.5 * p.static_N and amount > 0.1:
        rate *= 0.50
    if start is not None:
        rate = min(rate, max(0.0, remaining - 0.08))
    # Account for pending travel before applying the next increment.
    room = max(0.8, p.lag * rate + 1.3)
    if command - actual > room and not v.recent_hits:
        rate *= 0.45
    if command - actual > room + 2.4:
        rate = 0.0
    return act(pad_step(v, p, rate, xyz), "advance", "probe supported face", rate)
