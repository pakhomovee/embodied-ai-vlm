"""Choose the current empty-hand maneuver from measurements and actual issued commands."""

import numpy as np

from allocation import select
from coupled import grip_offset
from decision import Decision, move, opened, physical_target, source_at_close
from geometry import face_angle, fk, wrap
from motion import bearing, norm, rel, solve, target, turn
from mount import crosswise, top_pitch
from residual import anticipate, sag
from revision import EXPERIMENTAL
from side_press import target_base


def rear_clearance(v, i, yaw, depth):
    """Leave more approach room when the open moving pad faces the model."""
    d = v.params.dynamics
    if max(d.sigma) < 7.0:
        return 0.0
    p = v.e.pos[i]
    if p[0] < 179.0 or p[2] > 62.0:
        return 0.0
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    if axis[0] < 0.25:
        return 0.0
    offset = v.e.pos[8:, :2] - p[:2]
    along = offset @ axis
    across = abs(offset @ [-axis[1], axis[0]])
    # Bound the motion of the moving fingertip in the direction of the
    # reference during a delayed approach. The fixed pad still needs
    # clearance from other stock on the opposite side.
    direct = along - (78.0 - depth)
    length = np.hypot(direct, across)
    need = 62.0 + 2.6 * max(d.sigma) + 1.45 * d.delay
    penalty = np.where((direct > 0) & (across < 75), need - length, 0.0)
    shift = float(np.clip(0.42 * penalty.max(), 0.0, min(38.0 - depth, 14.0)))
    if shift < 1.5:
        return 0.0
    around = v.e.pos[:8] - p
    back = -around[:, :2] @ axis
    flank = abs(around[:, :2] @ [-axis[1], axis[0]])
    mask = (back > 0) & (flank < 30.0) & (around[:, 2] > -24.0)
    if mask.any():
        shift = min(shift, max(0.0, back[mask].min() - depth - 32.0))
    return shift


def closing_toward_wall(v, s, i, yaw):
    """Detect stock that the moving finger could sweep into the work."""
    d = v.params.dynamics
    if d.delay < 3 or max(d.sigma) < 1.0 or i in s.ids or v.e.pos[i, 2] > 24.0:
        return False
    axis = np.array([np.cos(yaw), np.sin(yaw)])
    for j in s.ids:
        if j < 0 or v.e.pos[j, 2] > 24.0:
            continue
        q = v.e.pos[i, :2] - v.e.pos[j, :2]
        if norm(q) < 78.0 and q @ axis > 24.0:
            return True
    return False


def pinch(v, g, i, n, point, yaw, k, repair=False):
    e = v.e
    off = rel(v, i)
    depth, side = -off[0], off[1]
    noise = max(v.params.dynamics.sigma)
    if n >= 18 or n >= 6 and v.jaw < 12 or n >= 4 and (abs(side) > 27 or depth < -3 or depth > 53):
        return Decision(v.action(v.last, False), "recover", i, k, "empty closure")
    contact = e.pos[i].copy()
    if n and norm(contact - point) > 30:
        contact = point
    a = wrap(yaw + turn(face_angle(e.rot[i]) - yaw))
    if repair and e.pos[i, 2] > 25 and noise < 1:
        return Decision(v.action(v.last, True), "close", i, k, "centered on installed cube")
    height = 0.9 if noise < 1 else -5.0 if noise < 7 else 2.1
    reach = max(15.2, 19.0 - 1.35 * n) if noise < 1 or noise >= 7 else max(16.0, 23.0 - 1.45 * n)
    if noise >= 7.0 and n + v.params.dynamics.delay < 4:
        extra = rear_clearance(v, i, a, 21.0 if repair else 26.0)
        reach += extra * (4.0 - n - v.params.dynamics.delay) / 4.0
    if repair and e.pos[i, 2] > 68:
        height = 3.0
        reach = max(15.2, 23.0 - 1.35 * n)
    tip = np.radians(-11.0) if 7 <= noise < 9 and not repair else 0.0
    if tip:
        height = -6.0
    bias = 0.0
    if not repair and noise > 1:
        state = g.inspect(e, quiet=False, exclude=i)
        bias = grip_offset(v, g, state, i)
        if any("grid" in err for err in state.issues):
            planned = target_base(v, g, state, i, 0, before_pick=True)
            if planned and planned[1]:
                bias = -4.5 * planned[0].sign
    close_in = crosswise(v, i)
    if close_in is not None:
        tip = close_in[1]
        height = 0.5
        reach = max(15.5, 21.0 - 1.2 * n)
    action = move(v, contact, a, (-reach, bias, height), True, 0.35, tip=tip)
    return Decision(action, "close", i, k, "close on measured face")


def closing(v, g):
    i, n, pt, m = source_at_close(v)
    recent = next((h[3] for h in reversed(v.history[-3:]) if h[2] and h[3] >= 0), -1)
    if recent >= 0:
        return Decision(v.action(v.last, True), "secure", recent, -1, "possible intermittent load")
    if n >= 18 or v.jaw < 12 and n >= 6:
        return Decision(v.action(v.last, False), "recover", i, -1, "empty closure")
    occupied = np.linalg.norm(g.sites - pt, axis=1)
    repair = occupied.min() < 15.0
    k = int(occupied.argmin()) if repair else -1
    return pinch(v, g, i, n, pt, bearing(m), k, repair)


def acquire(v, g, s):
    e = v.e
    d = v.params.dynamics
    noise = max(d.sigma)
    pick = select(v, g, s)
    if pick is None:
        from decision import protect

        return Decision(protect(v), "wait", reason="recheck after settling")
    i, k, yaw = pick.body, pick.cell, pick.yaw
    p = e.pos[i]
    hand = e.hand[:3, 3]

    def result(action, phase, reason):
        return Decision(action, phase, i, k, reason)

    # Handle the folded initial posture without consulting a launch flag.
    if v.i < 25 and hand[2] < 62.0 and not any(h[2] or h[4][2] > 62.0 for h in v.history):
        q = v.last.copy()
        q[1:4] = np.array([-34.0, 20.0, 86.0]) - d.bias[1:4]
        return result(v.action(q, False), "launch", "clear folded start")
    duration = opened(v)
    since = min(duration, len(v.history))
    # Compare hand position to a fully open vertical approach, allowing
    # the known heading change through the last few degrees of wrist roll.
    high = pick.repair and p[2] > 68
    dep = 29.0 if high else 21.0 if noise < 1 or pick.repair else 25.0 if noise < 7 else 26.0
    back = rear_clearance(v, i, yaw, dep)
    dep += back
    tip = (
        np.radians(-11.0)
        if 7.0 <= noise < 9.0 and p[2] < 24.0 and not pick.remove and not pick.repair
        else 0.0
    )
    if g.sites[k, 2] > 120 and noise > 1 and p[2] < 24 and not pick.remove:
        tip = top_pitch(v, p, yaw, dep, pick.side)
    close_in = crosswise(v, i) if not pick.repair else None
    if close_in is not None:
        yaw, tip = close_in
        dep = 22.0
    off = rel(v, i)
    xy = np.hypot(off[0] + dep, off[1] - pick.side)
    pitch = abs(wrap(yaw - bearing(e.hand)))
    radius = norm(p[:2] - d.base[:2])
    hover = 34.0 if tip < 0.0 else 46.0
    h = p[2] + max(15.0, hover - min(31.0, 0.94 * max(0.0, 128.0 - radius)))
    if close_in is not None:
        h = p[2] + 9.5
    above = target(p, h)
    q, _, _ = solve(d.base, above, yaw, (-dep, pick.side, 1.0), 90.0, tip)
    swing = abs(q[0] - v.q[0]) > 14 or abs(q[4] - v.q[4]) > 24
    if noise > 1 and swing and norm(hand[:2] - p[:2]) > 73.0 and xy > 23.0:
        a = q + sag(v.gravity) - d.bias
        a[1:4] = np.array([-52.0, 27.0, 86.0]) - d.bias[1:4]
        if hand[2] < 85 and since < 15 and v.i > 25:
            a[0] = v.last[0]
            a[4] = v.last[4]
        return result(v.action(a, False), "transit", "rise before crossing")
    contact = 10.5 < -off[0] < 33.0 and abs(off[1]) < 12 and -8 < off[2] < 10 and pitch < 0.39
    if noise > 1 and 8 < -off[0] < 47 and abs(off[1]) < 15 and -10 < off[2] < 17 and pitch < 0.47:
        contact = True
    goal = physical_target(v, p, yaw, (-dep, pick.side, 3.0 if noise > 1 else 0.65), tip)
    # Reconstruct the recent descent from the actual command trajectory.
    near = bool(xy < 9.0 and pitch < 0.23 and -6.0 < off[2] < 61.0 and v.jaw > 30.0)
    locked = max(abs(goal - v.last)) < 4.5
    past = 0
    if since:
        ref = above[:2] - dep * np.array([np.cos(yaw), np.sin(yaw)])
        for age, r in enumerate(reversed(v.history[-min(since, 32) :]), 1):
            dz = r[4][2] - p[2]
            if norm(r[4][:2] - ref) < 10 and -10 < dz < 62 and r[1][5] > 29:
                past = age
    if noise >= 7 and not pick.repair:
        issued = np.clip(goal, v.last - 2 * v.cap, v.last + 2 * v.cap).clip(v.lower, v.upper)
        f = fk(d.base, anticipate(v, issued, 4))
        y = f[:3, :3].T @ (p - f[:3, 3])
        contact = bool(
            9 < -y[0] < 38 + 0.65 * back
            and abs(y[1]) < 12
            and -9 < y[2] < 15
            and -13 < off[2] < 50
            and xy < 40
            and pitch < 0.48
        )
    if v.jaw > 26.0 and contact and (locked or near or past or high):
        if (
            EXPERIMENTAL
            and -off[0] > 26.0
            and not pick.repair
            and not pick.remove
            and not v.recent_hits
            and closing_toward_wall(v, s, i, yaw)
        ):
            # Bring the fixed pad closer before closing. Otherwise the
            # moving jaw can launch the stock across the small free space.
            return result(
                move(v, p, yaw, (-19.5, pick.side, 1.0), False, 0.31, tip=tip),
                "descend",
                "shorten closing travel beside the wall",
            )
        if (
            EXPERIMENTAL
            and pick.repair
            and p[2] > 29.0
            and noise > 1
            and not v.recent_hits
            and -off[0] > 25.0
        ):
            # A moving pad can drag an upper cube and the loaded base
            # together. First reduce the free travel to the fixed face.
            return result(
                move(v, p, yaw, (-18.0, 0.0, 3.0), False, 0.23, tip=tip),
                "descend",
                "close the fixed-side gap above support",
            )
        if pick.repair and noise < 1 and p[2] > 29.0:
            adjusted = p.copy()
            adjusted[2] += 2.0
            aim = physical_target(v, adjusted, yaw, (-17.2, 0.0, 0.0))
            if max(abs(aim - v.last)) > 0.45 or max(abs(v.dq)) > 7.0:
                return result(
                    move(v, adjusted, yaw, (-17.2, 0.0, 0.0), False, 0.13, fine=True),
                    "descend",
                    "center on high cube",
                )
        return pinch(v, g, i, 0, p, yaw, k, pick.repair)
    if (near and (off[2] < 31 or past >= 3)) or (past >= 3 and pitch < 0.47 and xy < 36.0) or locked:
        height = 1.0 if close_in is not None else -4 if tip < 0 else 3.0 if noise > 1 else 0.65
        return result(
            move(
                v,
                p,
                yaw,
                (-dep, pick.side, height),
                False,
                0.19 if high else 0.47,
                tip=tip,
                fine=high and noise < 1,
            ),
            "descend",
            "lower between free faces",
        )
    return result(
        move(v, above, yaw, (-dep, pick.side, 1.0), False, 0.90, tip=tip),
        "approach",
        "move above selected cube",
    )
