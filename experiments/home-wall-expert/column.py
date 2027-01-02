"""Direct, gripped side contact at the foot of a loaded outer column.

With multiple levels a bare finger can disturb the riders. Pick a spare off center, turn its flat face to the wall and test
the measured wrist envelope. The support chain is never remapped to treat
a spare as a destination.
"""

from dataclasses import dataclass

import numpy as np

from geometry import face_angle, fk
from motion import Motion, approaches, bearing, norm, rel, solve, target, turn
from scoring import TABLE, pose_angles


@dataclass(frozen=True)
class ColumnPlan:
    k: int
    stack: tuple
    spare: int
    aim: float
    travel: float
    edge: float
    grip_y: float


def interior(v, g, s):
    """An unplaced supply can press an exposed front face, then return to stock."""
    if (
        max(v.params.dynamics.sigma) <= 1
        or v.remaining < 8 * 560
        or s.extra
        or not v.e.settled(s.ids, v.tol.settle)
    ):
        return
    ids = [i for i in s.ids if i >= 0]
    if len(ids) < 3 or len(ids) >= 8 or np.max(v.e.pos[ids, 2]) > 23.0:
        return
    for k, (col, z) in enumerate(g.cells):
        i = s.ids[k]
        if z or i < 0 or "grid" not in s.issues[k] or not v.e.support(i, TABLE):
            continue
        if any(set(e) - {"empty", "row", "grid"} for e in s.issues):
            continue
        sides = [
            s.ids[j]
            for j, (c, l) in enumerate(g.cells)
            if not l and abs(c - col) == 1 and s.ids[j] >= 0
        ]
        if len(sides) != 2:
            continue
        e = v.e
        b = e.pos[i]
        offset = g.sites[k] - b
        if not 1.7 < offset[0] < 6.0 or abs(offset[1]) > 2.65:
            continue
        if any(e.pos[h, 0] < b[0] + 0.9 or abs(e.pos[h, 1] - b[1]) < 28.2 for h in sides):
            continue
        if max(pose_angles(e.rot[[i] + sides])[0]) > 1.8:
            continue
        travel = float(np.clip(offset[0] - 0.12, 1.45, 5.4))
        if any(abs(b[0] + travel - e.pos[h, 0]) > 2.35 for h in sides):
            continue
        return k, (i,), travel, 0.0


def goal(v, geom, status):
    if -1 in status.ids:
        return interior(v, geom, status)
    if v.params.n >= 8 or v.remaining < 8 * 400 or status.extra:
        return
    e = v.e
    bad = {k for k, m in enumerate(status.issues) if m}
    if not bad or any(set(status.issues[k]) - {"row", "gap", "grid"} for k in bad):
        return
    if not e.settled(status.ids, v.tol.settle):
        return
    for k, (col, level) in enumerate(geom.cells):
        layers = geom.upper[k]
        if level or col not in (0, len(v.params.wall) - 1) or len(layers) < 2:
            continue
        # Keep the free-pad route at low noise. For a two-level column
        # under stronger jitter a held spare can contact the base directly.
        if len(layers) == 2 and max(v.params.dynamics.sigma) <= 1:
            continue
        if any(set(status.issues[m]) - {"row", "gap"} for m in bad if m not in layers):
            continue
        stack = tuple(status.ids[l] for l in layers)
        b = e.pos[list(stack)]
        diff = geom.sites[list(layers)] - b
        if not 2.6 < diff[0, 0] < 6.3 or max(abs(diff[:, 1])) > 2.45:
            continue
        if np.max(np.linalg.norm(np.diff(b[:, :2], axis=0), axis=1)) > 1.9:
            continue
        travel = float(np.clip(0.65 * diff[0, 0] + 0.35 * np.mean(diff[:, 0]), 1.5, 6.0))
        if max(np.linalg.norm(diff[:, :2] - [travel, 0], axis=1)) > 2.8:
            continue
        if np.max(pose_angles(e.rot[list(stack)])[0]) > 1.8:
            continue
        return k, stack, travel, 1.0 if col == 0 else -1.0


def plan(v, geom, status, attempts):
    request = goal(v, geom, status)
    if request is None or len(attempts.get(request[0], [])) >= 3:
        return
    k, stack, travel, edge = request
    tried = attempts.get(k, [])
    options = []
    p = v.e.pos
    base = p[stack[0]]
    for i, b in enumerate(p[:8]):
        if i in status.ids or not v.e.quiet[i] or not v.e.clear(i) or not v.e.support(i, TABLE):
            continue
        distance = float(
            np.min(np.linalg.norm(b[:2] - p[[j for j in status.ids if j >= 0], :2], axis=1))
        )
        if distance < 69:
            continue
        if any(
            q != i
            and q not in status.ids
            and y[2] > 0
            and -132 < y[0] - base[0] < -19
            and abs(y[1] - base[1]) < 59
            for q, y in enumerate(p[:8])
        ):
            continue
        for cost, yaw, margin in approaches(v, i, base):
            if margin < 3:
                continue
            cost += sum(
                350.0 if abs(np.arctan2(np.sin(old - yaw), np.cos(old - yaw))) < 0.6 else 160.0
                for body, old in tried
                if body == i
            )
            options.append(
                (cost + 2 * max(0.0, 114.0 - distance) + 0.16 * norm(b[:2] - base[:2]), i, yaw)
            )
    if options:
        _, i, yaw = min(options)
        offsets = (-6.5, -8.5, -5.5) if len(stack) <= 2 else (-11.6, -10.2, -12.45)
        return ColumnPlan(k, stack, i, yaw, travel, edge, offsets[len(tried)])


def grip_cloud(v):
    """Both physical jaw meshes in the instantaneous hand frame."""
    frame = v.e.hand
    mobile = v.e.finger
    fixed, other = v.grip_hulls
    pts = other @ mobile[:3, :3].T + mobile[:3, 3]
    return np.vstack((fixed, (pts - frame[:3, 3]) @ frame[:3, :3]))


def clearance(pts, column):
    """Lower bound on the distance from all jaws to the near stack face."""
    top = column[-1, 2] + 17.5
    # Include the upper housing if it comes down across the upper edge.
    near = pts[(pts[:, 2] < top + 20.0) & (abs(pts[:, 1] - column[0, 1]) < 56.0)]
    return float(column[:, 0].min() - 14.5 - np.max(near[:, 0], initial=-500.0))


class ColumnSlide:
    @staticmethod
    def prepare(v, g, plan):
        i = plan.spare
        status = g.inspect(v.e, exclude=i)
        current = goal(v, g, status)
        if not current or current[1] != plan.stack or v.e.grip != i or v.e.opposed_ticks < 8:
            return
        off = rel(v, i)
        pair = len(plan.stack) <= 2
        if not (12.5 < -off[0] < 16.5 and abs(off[1]) < 14.0 and -9.0 < off[2] < 9.0):
            return
        if not pair and off[1] >= -6.0:
            return
        b = v.e.pos[plan.stack[0]]
        d = v.params.dynamics
        yaw = np.pi / 2 + turn(bearing(v.e.hand) - face_angle(v.e.rot[i]))
        neutral = min(93.0, v.upper[3] + d.bias[3] - 0.9)
        hull = grip_cloud(v)
        column = v.e.pos[list(plan.stack)]
        heights = [max(18.8, 13.5 - off[2])]
        side = [0.0] if len(plan.stack) == 1 else [6.0]
        pitch_options = (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 0.01, -1.5, -3.0)
        if pair:
            # Choose a crosswise grip that puts the spare closer to the
            # column than the knuckles. Check real hulls for both grips.
            if off[1] > 0:
                yaw -= np.pi
            heights.append(23.0)
            if len(plan.stack) > 1:
                side.extend([12.0, 16.0])
            pitch_options += (-5.0, -7.0)
        for side_offset in side:
            for height in heights:
                shelf = target(b, height)
                shelf[0] -= 29.0
                shelf[1] += plan.edge * side_offset
                for pitch in pitch_options:
                    tip = np.radians(pitch)
                    q, angle, slack = solve(d.base, shelf, yaw, off, neutral, tip)
                    if slack < 0.25 or abs(angle - tip) > 0.012 or q[2] > 57.0:
                        continue
                    if np.min(q - d.bias - v.lower) < 1.0 or np.min(v.upper - (q - d.bias)) < 0.4:
                        continue
                    m = fk(d.base, q)
                    pts = hull @ m[:3, :3].T + m[:3, 3]
                    margin = clearance(pts, column)
                    if margin < 1.5 or min(pts[:, 2]) < 1.0:
                        continue
                    return ColumnSlide(v, plan, yaw, tip, shelf, margin, current[2])

    def __init__(self, v, plan, yaw, tip, shelf, margin, distance):
        self.i = plan.spare
        self.cell = plan.k
        self.ids = list(plan.stack)
        self.peers = (
            [
                k
                for k, pt in enumerate(v.e.pos[:8])
                if k != plan.spare
                and k not in self.ids
                and norm(pt[:2] - v.e.pos[self.ids[0], :2]) < 38.0
            ]
            if len(plan.stack) == 1
            else []
        )
        self.cross_drift = 0.0
        self.j = self.ids[0]
        self.original = v.e.pos[:8].copy()
        self.b = self.original[self.j]
        self.aim = yaw
        self.tip = tip
        self.start = v.i
        self.margin = margin
        self.closest = 1e4
        self.distance = distance
        self.shelf = shelf.copy()
        self.shelf[0] -= 8.0
        self.front = target(self.shelf, 51.0)
        self.front[0] -= 18.0
        self.via = target(self.front, 76.0)
        self.via[1] = v.params.layout.copy[1] + np.copysign(
            99.0, self.original[self.i, 1] - v.params.layout.copy[1]
        )
        self.m = Motion()
        self.age = 0
        self.state = "fold"
        self.lead = self.shelf[0]
        self.maxstep = self.drift = self.peak = self.advance = 0.0
        self.contacts = 0
        self.reason = None
        self.done = False
        d = v.params.dynamics
        self.mu = 0.225 * (d.wood + d.table)
        self.static = 0.00981 * self.mu * sum(v.mass[self.ids])
        self.lag = d.delay + (d.servo_ticks + 12) / 8.0
        self.speed = (
            0.074
            * np.clip(self.mu / 0.45, 0.73, 1.1)
            * np.clip((d.damping[1] / d.k[1]) ** 0.25, 0.9, 1.1)
        )
        self.speed *= np.sqrt(3.0 / len(self.ids))
        self.old = 0.0
        self.entrycontact = 0
        self.path = []

    def change(self, state):
        self.state = state
        self.age = 0

    def act(self, v):
        self.age += 1
        e = v.e
        i = self.i
        pos = e.pos[i]
        off = rel(v, i)
        col = e.pos[self.ids]
        b = col[0]
        if e.grip != i:
            self.reason = "payload slipped"
            self.done = True
            return v.action(v.last, True)
        ray = turn(bearing(e.hand) - face_angle(e.rot[i]) - self.aim)
        self.aim += np.clip(ray, -0.004, 0.004)
        delta = col - self.original[self.ids]
        slip = float(np.max(np.linalg.norm(delta - delta[0], axis=1)))
        self.drift = max(self.drift, slip)
        force = v.side_loads.get(tuple(sorted((i, self.j))), 0.0)
        self.peak = max(force, self.peak)
        self.contacts += int(force > 0)
        travel = b[0] - self.b[0]
        left = self.distance - travel
        beyond = max(0.0, travel - self.old) * self.lag
        self.old = travel
        world = grip_cloud(v) @ e.hand[:3, :3].T + e.hand[:3, 3]
        clear = clearance(world, col)
        if self.state in ("down", "press"):
            self.closest = min(self.closest, clear)
        if self.age % 6 == 0:
            self.path.append((v.i, self.state, travel, slip, clear, force))
        if self.reason is None:
            if self.peers:
                self.cross_drift = max(
                    self.cross_drift, *(norm(e.pos[h] - self.original[h]) for h in self.peers)
                )
            if v.recent_hits & ~(1 << i) or v.recent_table:
                self.reason = "arm contact"
            elif self.cross_drift > 0.45 or any(
                v.side_loads.get(tuple(sorted((i, h))), 0.0) > 0.02 for h in self.peers
            ):
                self.reason = "adjacent contact"
            elif self.state in ("down", "press") and clear < 0.6:
                self.reason = "wrist clearance"
            elif slip > 0.75 or max(abs(delta[:, 2])) > 0.8 or max(abs(delta[:, 1])) > 0.9:
                self.reason = "column drift"
            elif max(pose_angles(e.rot[self.ids])[0]) > 2.8:
                self.reason = "tilt"
            elif not all(
                (v.recent_support[h] & (1 << l)) for h, l in zip(self.ids, [TABLE] + self.ids)
            ):
                self.reason = "support"
            elif force > max(1.0, 7 * self.static):
                self.reason = "load"
            elif left < 0.31 or (self.contacts and left < 0.95 and beyond > left - 0.2):
                self.reason = "brake"
            elif v.i - self.start > 325 or self.age > (202 if self.state == "press" else 105):
                self.reason = "time limit"
            if self.reason:
                self.retract = (
                    v.last.copy()
                    if self.state == "press" or self.state == "down" and b[0] - pos[0] < 42
                    else None
                )
                self.travel_at_brake = float(travel)
                self.exit = pos.copy()
                self.exit[0] -= min(10.0, max(0.0, pos[0] - self.b[0] + 49))
                self.change("back")

        def go(dest, speed, pitch=0.0):
            return self.m.go(v, dest, self.aim, off, True, speed, tip=pitch, precision=True)

        if self.state == "fold":
            if self.age > 12 and norm(pos - self.via) < 9 and pos[0] < b[0] - 51:
                self.change("front")
            else:
                return go(self.via, 0.55)
        if self.state == "front":
            if self.age > 15 and norm(pos - self.front) < 8 and pos[0] < b[0] - 52:
                self.change("down")
            else:
                return go(self.front, 0.52)
        if self.state == "down":
            step_motion = max(norm(pos - h[5][i]) for h in v.history[-4:])
            if self.age > 22 and norm(pos - self.shelf) < 2.45 and step_motion < 0.65:
                self.lead = pos[0]
                self.issue_start = v.last.copy()
                self.origin_x = pos[0]
                increment = np.array([0.0, 0.0, 0.0, 0.05, 0.0])

                def depth(q):
                    m = fk(v.params.dynamics.base, q)
                    return m[0, 3] + m[0, :3] @ off

                self.lever = (depth(v.q - increment) - depth(v.q + increment)) / 0.1
                self.change("press")
            else:
                path = self.shelf.copy()
                path[2] = max(self.shelf[2], self.front[2] - self.age * 1.65)
                path[0] -= 0.48 * (path[2] - self.shelf[2])
                tip = self.tip - min(0.10, 0.009 * max(0.0, self.b[0] - 29.0 - path[0]))
                return go(path, 0.28, tip)
        if self.state == "press":
            gap = b[0] - pos[0] - 29.0
            step = min(0.35 if gap > 3.3 else float(self.speed), max(0.0, left * 0.25))
            if force > 3.0 * self.static or beyond > left:
                step *= 0.25
            self.maxstep = max(self.maxstep, step)
            if gap <= 3.3:
                self.advance = max(self.advance, step)
            self.lead = min(
                self.lead + step,
                self.b[0] + self.distance - 28.0,
                pos[0] + max(1.4, step * (self.lag + 3.0)),
            )
            # A small wrist arc isolates this submillimetre stroke from
            # shoulder and elbow stiction near the folded arm limit.
            if 2.0 < self.lever < 3.6:
                dest = self.issue_start.copy()
                dest[3] -= np.clip((self.lead - self.origin_x) / self.lever, 0.0, 6.5)
                return v.action(dest, True)
            cmd = self.shelf.copy()
            cmd[0] = self.lead
            tip = self.tip - min(0.07, 0.008 * max(0.0, b[0] - 29.0 - cmd[0]))
            return go(cmd, 0.065, tip)
        if self.state == "back" and self.retract is not None:
            # The elbow may reach its folded mechanical envelope during
            # Cartesian retreat. Unload first with the wrist and leave the
            # elbow command unchanged until the spare has cleared the wall.
            goal = self.retract.copy()
            goal[3] += min(6.5 if self.age > 20 else 4.6, 0.52 * (self.age + 1))
            if self.age >= self.lag + 9 and b[0] - pos[0] > 37.0 and force == 0.0:
                self.lift_origin = v.last.copy()
                self.change("up")
            elif self.age > 38:
                self.done = True
                self.reason = "insufficient exit room"
                return v.action(v.last, True)
            else:
                return v.action(goal, True)
        if self.state == "up" and self.retract is not None:
            if pos[2] > 57.0 or self.age > 44:
                self.done = True
                return v.action(v.last, True)
            cmd = self.lift_origin.copy()
            rise = min(20.0, 0.70 * (1 + self.age), max(0.0, v.upper[3] - cmd[3]))
            cmd[1] -= rise
            cmd[3] += rise
            return v.action(cmd, True)
        if self.state == "back":
            if self.age > self.lag + 4 and (b[0] - pos[0] > 35 or self.age > 31):
                self.change("up")
            else:
                return go(self.exit, 0.18, self.tip)
        if self.state == "up":
            if pos[2] > 57 or self.age > 42 or v.i - self.start > 396:
                self.done = True
                return v.action(v.last, True)
            point = target(self.exit, min(67.0, pos[2] + 16))
            return go(point, 0.25)
        raise RuntimeError(self.state)

    def record(self, v):
        return dict(
            start=self.start,
            stop=v.i,
            mechanism="interior" if self.peers else "column",
            adjacent_motion=self.cross_drift,
            held=self.i,
            body=self.j,
            axis=[1.0, 0.0],
            reason=self.reason,
            distance=self.distance,
            travel=v.e.pos[self.j, 0] - self.b[0],
            travel_at_brake=getattr(self, "travel_at_brake", None),
            peak_side_N=self.peak,
            contact_controls=self.contacts,
            max_step=self.maxstep,
            probe_step=self.advance,
            nominal_static_N=self.static,
            lag=self.lag,
            riders=self.ids[1:],
            rider_drift=self.drift,
            original=self.original.tolist(),
            shift=(v.e.pos[:8] - self.original).tolist(),
            margin=self.margin,
            closest=self.closest,
            pitch=np.degrees(self.tip),
            shelf=self.shelf,
            heading=self.aim,
            samples=self.path,
        )
