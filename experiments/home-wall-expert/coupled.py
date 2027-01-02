"""Plan an end-face correction for a partially completed two-column wall.

A retained loose cube can act on one end of the wall. Contact, braking
and clearance decisions use only observed positions and real side loads.
"""

import numpy as np

from clearance import part_margin
from column import grip_cloud
from decision import Decision, move
from geometry import face_angle, fk
from motion import bearing, rel, solve, target, turn
from residual import sag
from scoring import TABLE, face_gap, pose_angles
from seam import options
from side_press import Stroke


def eligible(v, s):
    return (
        len(v.params.wall) == 2
        and 1.0 < max(v.params.dynamics.sigma) < 7.0
        and not s.extra
        and -1 in s.ids
        and sum(i >= 0 for i in s.ids) >= 4
        and not any(set(err) - {"empty", "gap"} for err in s.issues)
    )


def pending_gap(v, g, s):
    if not eligible(v, s) or max(s.gap) <= v.tol.gap:
        return ()
    return options(v, g, s) or ()


def grip_offset(v, g, s, i):
    # Choose the hand side from the measured wall rather than trusting
    # the cell that an earlier controller might have selected.
    if i in s.ids:
        return 0.0
    candidates = pending_gap(v, g, s)
    if not candidates:
        return 0.0
    return -candidates[0][3] * 6.5


def clearance_plan(v, g, s, i, option, yaw, hull):
    k, group, adjacent, edge, distance = option
    d = v.params.dynamics
    e = v.e
    f = e.pos[group[0]]
    obs = [j for j in range(len(e.pos)) if i != j]
    rot = e.rot[obs]
    others = e.pos[obs]
    if any(
        j not in s.ids and abs(e.pos[j, 0] - f[0]) < 52.0 and 19.0 < edge * (e.pos[j, 1] - f[1]) < 89.0
        for j in range(8)
        if j != i
    ):
        return
    bias = sag(v.gravity) - d.bias
    off = rel(v, i)
    wrist = min(94.0, v.upper[3] - bias[3] - 0.8)
    level = g.cells[k][1]
    if level > 2 or abs(off[1]) > 13.8 or not 12.5 < -off[0] < 16.8 or abs(off[2]) > 10.0:
        return
    for height in (max(18.5, 14.0 - off[2]), 22.5, 26.0):
        for dx in (0.0, -5.0, 5.0):
            dest = f.copy()
            dest[:2] += [dx, edge * 29.0]
            dest[2] = height + level * 29.0
            q, angle, slack = solve(d.base, dest, yaw, off, wrist)
            if (
                abs(angle) > 0.085
                or q[2] > 57.0
                or slack < 1.0
                or min(np.minimum(q + bias - v.lower, v.upper - q - bias)) < 0.5
            ):
                continue
            m = fk(d.base, q)
            verts = hull @ m[:3, :3].T + m[:3, 3]
            if verts[:, 2].min() < 1.0 or part_margin(verts, v.hull_starts, others, rot) < 1.7:
                continue
            return dest


def retreat(v, g, s, i, k, edge, reason):
    change = v.last.copy()
    change[[0, 4]] -= edge * 0.28
    return Decision(v.action(change, True), "clear_side", i, k, reason)


def physical_edge(v, g, s, i):
    """Identify a genuinely adjacent tool from its position and prior movement."""
    p = v.e.pos[i]
    candidates = []
    for k, (c, z) in enumerate(g.cells):
        j = s.ids[k]
        if j < 0 or (1 - c, z) not in g.cells:
            continue
        peer = s.ids[g.cells.index((1 - c, z))]
        if peer < 0:
            continue
        edge = 1.0 - 2 * c
        dx, dy, dz = p - v.e.pos[j]
        if abs(dx) > 10.0 or not 22.0 < dy * edge < 41.0 or not -3.0 < dz < 16.0:
            continue
        candidates.append((abs(dz - 5), k, j, peer, edge, dy * edge - 29.0))
    return min(candidates)[1:] if candidates else None


def translate(v, g, s, i):
    if not eligible(v, s):
        return
    e = v.e
    p = e.pos[i]
    off = rel(v, i)
    kinematics = physical_edge(v, g, s, i)
    gaps = any("gap" in err for err in s.issues)
    if not gaps and not kinematics:
        return
    if v.recent_hits & ~(1 << i) or v.recent_table:
        return
    yaw = turn(bearing(e.hand) - face_angle(e.rot[i]))
    d = v.params.dynamics
    # A seated tool near a side can already be in contact even though
    # one or more moving bodies cannot pass the quiet interval yet.
    if kinematics:
        k, j, peer, edge, approach = kinematics
        col, level = g.cells[k]
        group = [s.ids[a] for a in g.upper[k] if s.ids[a] >= 0]
        members = g.upper[k]
        distances = []
        for a in members:
            z = g.cells[a][1]
            if s.ids[a] < 0 or (1 - col, z) not in g.cells:
                continue
            t = s.ids[g.cells.index((1 - col, z))]
            if t >= 0:
                distances.append(face_gap(e.pos, e.rot, s.ids[a], t))
        low = g.below[k]
        parent = TABLE if low < 0 else s.ids[low]

        def leave(why):
            return retreat(v, g, s, i, k, edge, why)

        if (
            parent < 0
            or not all(
                e.support(a, b) and v.recent_support[a] & (1 << b)
                for a, b in zip(group, [parent] + group)
            )
            or any(not e.clear(b) for b in group)
            or len(group) > 3
        ):
            return leave("check support after side motion")
        mass = sum(v.mass[group])
        mu = 0.225 * (d.wood + d.table) if parent == TABLE else 0.45 * d.wood
        static = 0.00981 * mass * mu
        force = v.side_loads.get(tuple(sorted((i, j))), 0.0)
        lag = d.delay + (d.servo_ticks + 12.0) / 8.0
        measured = (
            max(0.0, edge * (v.history[-2][5][j, 1] - e.pos[j, 1])) if len(v.history) > 1 else 0.0
        )
        left = min(distances)
        # The supplied command history contains actual motions. An
        # outward arm request while alongside this edge means unload
        # first, including the period while the servo queue still drives
        # the tool inward. Reinterpret only after the faces have parted.
        motion = 0.0
        if len(v.history) >= 2:
            steps = v.last - v.history[-2][0]
            motion = edge * steps[0]
        near_face = any(
            h[2]
            and h[3] == i
            and abs(h[5][i, 0] - h[5][j, 0]) < 10.0
            and abs(h[5][i, 2] - h[5][j, 2]) < 15.0
            and 23.0 < edge * (h[5][i, 1] - h[5][j, 1]) < 30.8
            for h in v.history[-18:]
        )
        retreating = bool(
            len(v.history) >= 2 and near_face and motion < -0.06 and edge * steps[4] < -0.06
        )
        if (
            not gaps
            or left < 0.11
            or retreating
            or (force > 0 and left < min(0.7, 0.13 + measured * lag))
        ):
            if approach < 6.5:
                change = v.last.copy()
                change[[0, 4]] -= edge * 0.25
                return Decision(
                    v.action(change, True),
                    "clear_side",
                    i,
                    k,
                    "unload after closing interface",
                    stroke=Stroke(
                        j,
                        tuple(group[1:]),
                        (0.0, -edge),
                        left,
                        0.0,
                        static,
                        lag,
                        force,
                        "unload",
                        "seam",
                        parent,
                    ),
                )
            if not e.settled(s.ids, v.tol.settle):
                return Decision(v.action(v.last, True), "seam_wait", i, k, "let pressure subside")
        elif force > max(0.95, 7 * static) or max(pose_angles(e.rot[group])[0]) > 2.8:
            return leave("contact limit")
        # Re-enter the face only with confirmed clearance. Once the
        # actual tool is level, use a small pure pan with compensating roll.
        elif (
            approach < 6.5
            and abs(e.pos[j, 0] - p[0]) < 7.0
            and (max(abs(v.dq)) < 12.0 or force > 0.0 or approach < 2.0 and motion > 0.0)
        ):
            gap = part_margin(
                grip_cloud(v) @ e.hand[:3, :3].T + e.hand[:3, 3],
                v.hull_starts,
                np.delete(e.pos, i, axis=0),
                np.delete(e.rot, i, axis=0),
            )
            if gap < 0.85:
                return leave("insufficient jaw clearance")
            speed = (
                0.062
                * np.clip(mu / 0.45, 0.75, 1.1)
                * np.clip((d.damping[0] / d.k[0]) ** 0.25, 0.92, 1.06)
            )
            step = min(0.24 if approach > 3.2 else speed, left * 0.25)
            if force > static * 3.0 or measured * lag > left:
                step *= 0.25
            q = v.last.copy()
            q[[0, 4]] += edge * np.degrees(step / max(110.0, p[0] - d.base[0]))
            return Decision(
                v.action(q, True),
                "seam_press",
                i,
                k,
                "close measured seam",
                stroke=Stroke(
                    j,
                    tuple(group[1:]),
                    (0.0, -edge),
                    left,
                    step,
                    static,
                    lag,
                    force,
                    "advance",
                    "seam",
                    parent,
                ),
            )
        if not gaps:
            return
        if approach < 3.0 and not e.settled(s.ids, v.tol.settle):
            return Decision(v.action(v.last, True), "seam_wait", i, k, "measure transmitted motion")
    choices = pending_gap(v, g, s)
    if not choices:
        return
    hull = grip_cloud(v)
    ranked = []
    for option in choices:
        k, group, other, edge, travel = option
        # A pass through the other side of the wall would risk the
        # completed layers. Favor the physically nearer side.
        close = edge * (p[1] - e.pos[group[0], 1])
        if close < 0 and abs(close) < 102 and abs(p[0] - e.pos[group[0], 0]) < 36:
            continue
        ranked.append((int(close < 0), option))
    for _, opt in sorted(ranked):
        dest = clearance_plan(v, g, s, i, opt, yaw, hull)
        if dest is None:
            continue
        k, group, other, edge, travel = opt
        base = e.pos[group[0]]
        dx = p[0] - dest[0]
        gap = edge * (p[1] - base[1]) - 29.0
        high = max(85.0, max(e.pos[j, 2] for j in s.ids if j >= 0) + 45.0)
        if abs(dx) > 17 or gap < -0.8 or gap > 46.0:
            aim = target(dest, high)
            aim[1] += edge * 27.0
            if p[2] < high - 17.0 and (gap < 0.0 or abs(dx) > 38.0):
                aim = target(p, high)
                return Decision(
                    move(v, aim, bearing(e.hand), off, True, 0.43, fine=True),
                    "lift",
                    i,
                    k,
                    "lift for end access",
                )
            return Decision(
                move(v, aim, yaw, off, True, 0.43, fine=True), "seam_route", i, k, "reach open side"
            )
        if abs(dx) > 4.0 or gap > 11.0 or p[2] > dest[2] + 6.0:
            dest[1] += edge * 7.0
            return Decision(
                move(v, dest, yaw, off, True, 0.18, fine=True),
                "seam_lower",
                i,
                k,
                "align beside end face",
            )
        dest[1] += edge * 5.0
        return Decision(
            move(v, dest, yaw, off, True, 0.12, fine=True), "seam_lower", i, k, "check face alignment"
        )
