"""Close a gap at an exposed row end by moving an intact pair with a spare."""

from dataclasses import dataclass

import numpy as np

from clearance import part_margin
from column import grip_cloud
from geometry import face_angle, fk
from motion import Motion, approaches, bearing, norm, rel, solve, target, turn
from scoring import TABLE, face_gap, pose_angles
from seam import correction, options


@dataclass(frozen=True)
class EndPlan:
    k: int
    stack: tuple
    adjacent: int
    spare: int
    aim: float
    edge: float
    grip_y: float


def request(v, g, s):
    e = v.e
    if -1 in s.ids:
        return correction(v, g, s)
    if (
        v.params.n >= 8
        or s.complete
        or s.extra
        or v.remaining < 8 * 455
        or max(v.params.dynamics.sigma) <= 1.0
        or not e.settled(s.ids, v.tol.settle)
        or any(set(r) - {"gap", "row", "grid"} for r in s.issues)
    ):
        return
    for k, (c, z) in enumerate(g.cells):
        if z or c not in (0, len(v.params.wall) - 1) or len(g.upper[k]) != 2:
            continue
        edge = 1.0 if c == 0 else -1.0
        near = next((l for l, (cc, ll) in enumerate(g.cells) if ll == 0 and abs(c - cc) == 1), None)
        if near is None:
            continue
        members = tuple(s.ids[l] for l in g.upper[k])
        adjacent = s.ids[near]
        if any(
            r and key not in g.upper[k] and set(r) - {"row", "gap"} for key, r in enumerate(s.issues)
        ):
            continue
        b = e.pos[list(members)]
        x = b[0] - e.pos[adjacent]
        dist = edge * x[1] - 29.0
        if not 1.6 < dist < 6.8 or abs(x[0]) > 2.2 or norm(b[0, :2] - b[1, :2]) > 1.7:
            continue
        if face_gap(e.pos, e.rot, members[0], adjacent) < 1.1:
            continue
        if max(pose_angles(e.rot[list(members)])[0]) > 1.5:
            continue
        residual = b[:, :2] - g.sites[list(g.upper[k]), :2] - [0, edge * dist]
        if np.linalg.norm(residual, axis=1).max() > 2.35:
            continue
        return k, members, adjacent, edge, dist


def plan(v, g, s, attempts):
    if -1 in s.ids:
        # A well-aligned entry can still be blocked by a loose cube.
        # Check the other exposed side before dismantling the wall.
        for intent in options(v, g, s) or ():
            route = select(v, g, s, attempts, intent)
            if route is not None:
                return route
        return
    intent = request(v, g, s)
    if intent is not None:
        return select(v, g, s, attempts, intent)


def select(v, g, s, attempts, intent):
    k, members, adjacent, edge, _ = intent
    used = attempts.get(k, [])
    if len(used) >= 2:
        return
    base = v.e.pos[members[0]]
    sites = v.e.pos[[j for j in s.ids if j >= 0]]
    choices = []
    for i, b in enumerate(v.e.pos[:8]):
        if i in s.ids or not v.e.quiet[i] or not v.e.clear(i) or not v.e.support(i, TABLE):
            continue
        d = np.linalg.norm(sites[:, :2] - b[:2], axis=1).min()
        if d < 69:
            continue
        if any(
            j != i
            and j not in s.ids
            and p[2] > 0
            and abs(p[0] - base[0]) < 57
            and 19.0 < edge * (p[1] - base[1]) < 124
            for j, p in enumerate(v.e.pos[:8])
        ):
            continue
        for cost, yaw, margin in approaches(v, i, base):
            if margin < 3:
                continue
            penalty = sum(230.0 for old, _ in used if old == i)
            choices.append(
                (cost + penalty + 0.14 * norm(b[:2] - base[:2]) + 2.0 * max(0.0, 100.0 - d), i, yaw)
            )
    if choices:
        _, i, yaw = min(choices)
        return EndPlan(k, members, adjacent, i, yaw, edge, -edge * (6.5 if not used else 9.0))


def margin(points, stack, edge):
    # Whole swept arm housing below the top of the pair plus margin.
    near = points[(points[:, 2] < stack[-1, 2] + 37.5) & (abs(points[:, 0] - stack[0, 0]) < 60.0)]
    return float(np.min(edge * (near[:, 1] - stack[0, 1]), initial=300.0) - 14.5)


def continuing_grip(v, plan, off, previous_peak):
    """Check a settled off-center grasp after a successful lower stroke."""
    i = plan.spare
    if (
        v.e.grip != i
        or v.e.opposed_ticks < 128
        or len(v.history) < 16
        or not 13.0 < -off[0] < 15.7
        or abs(off[2]) > 4.0
        or -plan.edge * off[1] < 8.0
        or abs(off[1]) >= 15.0
        or previous_peak <= 0.0
    ):
        return False
    d = v.params.dynamics
    # Compare two-pad sliding capacity against the prior measured peak
    # and the estimated load to move this smaller group of riders.
    lower = float(np.min(v.e.load[i]) * 240.0)
    mu = 0.5 * (0.36 * d.wood + 0.34 * d.jaw)
    weight = 0.00981 * v.mass[i]
    breakaway = 0.45 * d.wood * 0.00981 * sum(v.mass[list(plan.stack)])
    if 2.0 * lower * mu < max(1.5, 4.0 * (weight + max(previous_peak, breakaway))):
        return False
    for record in v.history[-16:]:
        if record[3] != i or not record[2]:
            return False
        m = fk(d.base, record[1])
        contact = m[:3, :3].T @ (record[5][i] - m[:3, 3])
        if norm(contact - off) > 0.40:
            return False
    return True


class EndSlide:
    @staticmethod
    def prepare(v, g, plan, *, previous_peak=None):
        i = plan.spare
        state = g.inspect(v.e, exclude=i)
        intent = correction(v, g, state, cell=plan.k) if -1 in state.ids else request(v, g, state)
        if (
            intent is None
            or intent[1] != plan.stack
            or intent[2] != plan.adjacent
            or v.e.grip != i
            or v.e.opposed_ticks < 8
        ):
            return
        off = rel(v, i)
        edge = plan.edge
        extension = abs(off[1]) >= 14
        if extension and (previous_peak is None or not continuing_grip(v, plan, off, previous_peak)):
            return
        if not (12.5 < -off[0] < 16.5 and -9 < off[2] < 9):
            return
        d = v.params.dynamics
        stack = v.e.pos[list(plan.stack)]
        base = stack[0]
        hull = grip_cloud(v)
        yaw = turn(bearing(v.e.hand) - face_angle(v.e.rot[i]))
        neutral = min(93.0, v.upper[3] + d.bias[3] - 0.9)
        below = g.below[plan.k]
        parent = state.ids[below] if below >= 0 else TABLE
        if parent < 0:
            return
        height = 29.0 * g.cells[plan.k][1]
        partial = -1 in state.ids
        other = [j for j in range(len(v.e.pos)) if j != i]
        z_choices = [max(18.5, 14.0 - off[2]) + height, 22.5 + height]
        if partial:
            z_choices.extend([26.0 + height, 28.0 + height])
        for z in z_choices:
            for dx in (0.0, -5.0, 6.0):
                goal = target(base, z)
                goal[:2] += [dx, edge * 29.0]
                q, angle, slack = solve(d.base, goal, yaw, off, neutral)
                if slack < 1.0 or q[2] > 57.0 or abs(angle) > 0.07:
                    continue
                if min(np.minimum(q - d.bias - v.lower, v.upper - q + d.bias)) < 0.65:
                    continue
                m = fk(d.base, q)
                pts = hull @ m[:3, :3].T + m[:3, 3]
                gap = (
                    part_margin(pts, v.hull_starts, v.e.pos[other], v.e.rot[other])
                    if partial
                    else margin(pts, stack, edge)
                )
                if gap < (3.5 if extension else 1.6) or pts[:, 2].min() < 1.0:
                    continue
                op = EndSlide(v, plan, goal, yaw, gap, intent[4], parent, state.ids)
                op.interfaces = []
                op.brake_next = False
                op.probe_count = 0
                op.probe_limit = None
                if previous_peak is not None and partial and parent != TABLE:
                    for body in plan.stack:
                        c, level = g.cells[state.ids.index(body)]
                        other = (c + int(edge), level)
                        if other in g.cells:
                            peer = state.ids[g.cells.index(other)]
                            if peer >= 0:
                                op.interfaces.append((body, peer))
                return op

    def __init__(self, v, plan, goal, yaw, gap, distance, parent, occupied):
        self.parent = parent
        self.partial = -1 in occupied
        self.obstacles = [j for j in range(len(v.e.pos)) if j != plan.spare]
        self.remain = [j for j in occupied if j >= 0 and j not in plan.stack]
        self.work_drift = 0.0
        self.rise_limit = max(62.0, goal[2] + 34.0)
        self.i = plan.spare
        self.entry = rel(v, self.i).copy()
        self.extended = abs(self.entry[1]) >= 14.0
        self.retention_drift = 0.0
        self.cell = plan.k
        self.j = plan.stack[0]
        self.ids = list(plan.stack)
        self.neighbor = plan.adjacent
        self.edge = plan.edge
        self.start = v.i
        self.aim = yaw
        self.margin = gap
        self.closest = 1e3
        self.original = v.e.pos[:8].copy()
        self.distance = distance
        self.stop_at = goal.copy()
        self.stop_at[1] += self.edge * 6.5
        self.high = target(self.stop_at, max(86.0, goal[2] + 57.0))
        self.high[1] += self.edge * 50.0
        self.down = target(self.stop_at, max(42.0, goal[2] + 22.0))
        self.down[1] += self.edge * 17.0
        self.m = Motion()
        self.state = "above"
        self.age = 0
        self.done = False
        self.reason = None
        self.peak = self.maxstep = self.slip = self.drift = self.old = self.contacts = self.advance = (
            0.0
        )
        d = v.params.dynamics
        self.lag = d.delay + (d.servo_ticks + 12) / 8.0
        mu = 0.225 * (d.wood + d.table) if parent == TABLE else 0.45 * d.wood
        self.static = 0.00981 * mu * sum(v.mass[self.ids])
        self.speed = (
            0.070 * np.clip(mu / 0.45, 0.75, 1.1) * np.clip((d.damping[0] / d.k[0]) ** 0.25, 0.92, 1.06)
        )
        if self.partial:
            self.speed *= 0.82
        self.pan = 0.0
        self.trace = []

    def next_level(self, v, g, status):
        # A second stroke can only start higher up the same column.
        # Reinspect all prior work and require a retained grasp, measured
        # contact, support and an unblocked approach from this actual pose.
        if (
            not self.partial
            or self.reason != "brake"
            or not self.contacts
            or len(self.ids) < 2
            or v.e.grip != self.i
            or v.e.opposed_ticks < 8
            or self.edge * (self.original[self.j, 1] - v.e.pos[self.j, 1]) < 0.20
            or self.work_drift > 0.55
            or not v.e.settled(status.ids, v.tol.settle)
        ):
            return
        for k, members, adjacent, edge, _ in options(v, g, status) or ():
            if (
                edge != self.edge
                or members[0] not in self.ids[1:]
                or g.cells[k][1] <= g.cells[self.cell][1]
            ):
                continue
            plan = EndPlan(k, members, adjacent, self.i, self.aim, edge, 0.0)
            command = self.prepare(v, g, plan, previous_peak=self.peak)
            if command is not None:
                return plan, command

    def brake(self, e, remaining, pending, force):
        if not self.brake_next:
            if remaining < 0.17:
                return True
            if not (self.contacts and remaining < pending + 0.12 and remaining < 0.88):
                return False
            # A breakaway jump on one sample overstates continued speed.
            # With enough clearance for pending motion, stop advancing
            # and remeasure every layer before making any further request.
            if (
                not self.interfaces
                or self.contacts != 1
                or self.state != "press"
                or not 0.44 < remaining < 0.85
                or self.closest <= 3.5
                or self.drift >= 0.12
                or self.slip >= 0.16
                or self.work_drift >= 0.15
                or force >= self.static * 2.2
            ):
                return True
            gaps = [face_gap(e.pos, e.rot, a, b) for a, b in self.interfaces]
            if min(gaps) <= max(0.40, pending + 0.065) or max(gaps) - pending <= 0.48:
                return True
            self.brake_next = True
            self.probe_limit = self.age + int(np.ceil(self.lag)) + 4
        gaps = [face_gap(e.pos, e.rot, a, b) for a, b in self.interfaces]
        if (
            min(gaps) < 0.105
            or max(gaps) < 0.58
            or remaining < 0.075
            or self.peak > self.static * 3.0
            or self.slip > 0.26
            or self.work_drift > 0.22
            or self.drift > 0.16
            or self.closest < 2.5
        ):
            return True
        if self.age < self.probe_limit:
            return False
        if self.probe_count >= 2:
            return True
        # Send one increment, then stop until its known command and servo
        # delays have elapsed. No more than two short probes per stroke.
        self.probe_count += 1
        self.probe_limit = self.age + int(np.ceil(self.lag)) + 4
        self.probe_step = min(0.048, 0.25 * remaining, 0.25 * min(gaps))
        return False

    def change(self, name):
        self.state = name
        self.age = 0

    def act(self, v):
        self.age += 1
        e = v.e
        i = self.i
        j = self.j
        sg = self.edge
        if e.grip != i:
            self.done = True
            self.reason = "grip lost"
            return v.action(v.last, True)
        off = rel(v, i)
        pos = e.pos[i]
        base = e.pos[j]
        self.aim += np.clip(turn(bearing(e.hand) - face_angle(e.rot[i]) - self.aim), -0.004, 0.004)
        delta = e.pos[self.ids] - self.original[self.ids]
        self.slip = max(self.slip, float(np.linalg.norm(delta - delta[0], axis=1).max()))
        if self.partial:
            self.work_drift = max(
                self.work_drift,
                float(
                    np.linalg.norm((e.pos[:8] - self.original)[self.remain], axis=1).max(initial=0.0)
                ),
            )
        self.drift = max(self.drift, norm(e.pos[self.neighbor] - self.original[self.neighbor]))
        moved = -sg * delta[0, 1]
        remaining = self.distance - moved
        pending = max(0.0, moved - self.old) * self.lag
        self.old = moved
        force = v.side_loads.get(tuple(sorted((i, j))), 0.0)
        high_force = max(
            (v.side_loads.get(tuple(sorted((i, b))), 0.0) for b in self.ids[1:]), default=0.0
        )
        self.peak = max(self.peak, force, high_force)
        self.contacts += int(force > 0)
        pts = grip_cloud(v) @ e.hand[:3, :3].T + e.hand[:3, 3]
        gap = (
            part_margin(pts, v.hull_starts, e.pos[self.obstacles], e.rot[self.obstacles])
            if self.partial
            else margin(pts, e.pos[self.ids], sg)
        )
        if self.state in ("approach", "press"):
            self.closest = min(self.closest, gap)
        if self.age % 5 == 0:
            self.trace.append((v.i, self.state, moved, self.slip, gap, force))
        self.retention_drift = max(self.retention_drift, norm(off - self.entry))
        if not self.reason:
            if self.extended and (self.retention_drift > 0.65 or abs(off[1]) > 15.2):
                self.reason = "tool slip"
            elif v.recent_hits & ~(1 << i) or v.recent_table:
                self.reason = "arm contact"
            elif (
                self.slip > 0.75
                or self.drift > 0.42
                or self.work_drift > 0.55
                or abs(delta[:, 0]).max() > 0.85
                or abs(delta[:, 2]).max() > 0.85
            ):
                self.reason = "drift"
            elif max(pose_angles(e.rot[self.ids])[0]) > 2.8:
                self.reason = "tilt"
            elif not all(
                v.recent_support[h] & (1 << b) for h, b in zip(self.ids, [self.parent] + self.ids)
            ):
                self.reason = "support"
            elif self.peak > max(0.95, 7 * self.static):
                self.reason = "load"
            elif self.state in ("approach", "press") and gap < 0.7:
                self.reason = "wrist clearance"
            elif self.brake(e, remaining, pending, force):
                self.reason = "brake"
            elif v.i - self.start >= 352 or self.age > (194 if self.state == "press" else 125):
                self.reason = "limit"
            if self.reason:
                self.exit = pos.copy()
                self.exit[1] += sg * min(10.5, max(0.0, 39.0 - sg * (pos[1] - base[1])))
                self.home = v.last.copy()
                self.near = self.state in ("press", "approach") and sg * (pos[1] - base[1]) < 42.0
                self.change("out")

        def move(t, scale):
            return self.m.go(v, t, self.aim, off, True, scale, precision=True)

        if self.state == "above":
            # First reach the exposed side above any adjacent row.
            if norm(pos - self.high) < 8.0 and self.age > 12:
                self.change("lower")
            else:
                return move(self.high, 0.6)
        if self.state == "lower":
            if norm(pos - self.down) < 5.0 and self.age > 15:
                self.change("approach")
            else:
                return move(self.down, 0.36)
        if self.state == "approach":
            steady = max(norm(pos - q[5][i]) for q in v.history[-4:])
            if self.age > 17 and norm(pos - self.stop_at) < 2.25 and steady < 0.65:
                # Use a pan plus the same wrist roll to hold the face
                # direction. Convert each mm to degrees at the live radius.
                self.home = v.last.copy()
                self.radius = max(110.0, pos[0] - v.params.dynamics.base[0])
                self.start_y = float(pos[1])
                self.change("press")
            else:
                return move(self.stop_at, 0.19)
        if self.state == "press" and self.brake_next:
            step = getattr(self, "probe_step", 0.0)
            if not step:
                return v.action(v.last, True)
            self.probe_step = 0.0
            self.advance += step
            cmd = self.home.copy()
            cmd[[0, 4]] += sg * np.degrees(self.advance / self.radius)
            return v.action(cmd, True)
        if self.state == "press":
            gap_to_base = sg * (pos[1] - base[1]) - 29.0
            step = min(0.32 if gap_to_base > 3.2 else self.speed, 0.25 * max(0.0, remaining))
            if force > self.static * 3.0 or pending > remaining:
                step *= 0.25
            actual = sg * (self.start_y - pos[1])
            self.advance = min(
                self.advance + step, actual + max(1.35, step * (self.lag + 3.0)), self.distance + 8.4
            )
            self.maxstep = max(self.maxstep, step)
            self.pan = float(np.degrees(self.advance / self.radius))
            cmd = self.home.copy()
            cmd[[0, 4]] += sg * self.pan
            return v.action(cmd, True)
        if self.state == "out":
            if self.age > self.lag + 5 and (sg * (pos[1] - base[1]) > 36.0 or self.age > 36):
                self.exit = pos.copy()
                self.change("up")
            elif self.near:
                cmd = self.home.copy()
                cmd[[0, 4]] -= sg * min(4.8, 0.25 * (1 + self.age))
                return v.action(cmd, True)
            else:
                return move(self.exit, 0.17)
        if self.state == "up":
            if pos[2] >= self.rise_limit or self.age > 55:
                self.done = True
                return v.action(v.last, True)
            return move(target(self.exit, min(self.rise_limit + 14.0, pos[2] + 22.0)), 0.32)
        raise RuntimeError(self.state)

    def record(self, v):
        return dict(
            start=self.start,
            stop=v.i,
            body=self.j,
            held=self.i,
            riders=self.ids[1:],
            mechanism="seam" if self.partial else "end_pair",
            parent=self.parent,
            work_drift_mm=self.work_drift,
            axis=[0.0, -self.edge],
            distance=self.distance,
            travel=(self.original[self.j, 1] - v.e.pos[self.j, 1]) * self.edge,
            reason=self.reason,
            peak_side_N=self.peak,
            contact_controls=self.contacts,
            closest=self.closest,
            margin=self.margin,
            extended=self.extended,
            grip_offset=self.entry.tolist(),
            grip_drift=self.retention_drift,
            brake_hold=self.brake_next,
            small_steps=self.probe_count,
            rider_drift=self.slip,
            neighbor_drift=self.drift,
            nominal_static_N=self.static,
            max_step=self.maxstep,
            lag=self.lag,
            original=self.original.tolist(),
            shift=(v.e.pos[:8] - self.original).tolist(),
            samples=self.trace,
        )
