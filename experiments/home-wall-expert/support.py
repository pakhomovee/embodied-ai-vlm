"""Recenter an exposed support before placing its own upper cube.

The genuinely retained payload presents a side face to the base. There is
no arm contact with the base in a valid correction and the transfer to the
upper cell resumes only after a fresh independent geometric inspection.
"""

from math import pi

import numpy as np

from geometry import face_angle, ik, wrap
from motion import Motion, bearing, norm, rel, target, turn
from scoring import TABLE, pose_angles


class SupportSlide:
    @staticmethod
    def correction(v, geom, status, low):
        j = status.ids[low]
        if j < 0:
            return None
        b = v.e.pos[j]
        diff = b - geom.sites[low]
        if abs(diff[2]) > 0.65:
            return None
        level = geom.cells[low][1]
        below = geom.below[low]
        site = geom.sites[low].copy()
        if level:
            if status.ids[below] < 0 or not status.valid[below]:
                return None
            parent = v.e.pos[status.ids[below]]
            site[:2] += 0.55 * (parent[:2] - site[:2])
            if not status.valid[low] and 1.20 < site[0] - b[0] < 6.4 and abs(b[1] - parent[1]) < 1.2:
                return 0, 1.0, site
        elif -8.8 < diff[0] < -2.65 and abs(diff[1]) < 1.8:
            return 0, 1.0, site
        # When an exposed base has moved outwards, restore the pair's
        # face spacing and stop before pushing through the next column.
        if abs(diff[0]) > 1.85 or abs(diff[1]) > 8.5:
            return None
        goal = geom.sites[low].copy()
        adj = [
            k
            for k, (col, z) in enumerate(geom.cells)
            if z == level and abs(col - geom.cells[low][0]) == 1 and status.ids[k] >= 0
        ]
        if len(adj) != 1:
            return None
        neighbor = adj[0]
        direction = float(np.sign(geom.sites[neighbor, 1] - goal[1]))
        expected = v.e.pos[status.ids[neighbor], 1] - direction * 29.0
        if abs(expected - goal[1]) > 2.15:
            return None
        gap = (expected - b[1]) * direction
        if not (0.70 if level else 1.10) < gap < (6.2 if level else 8.65):
            return None
        if level and norm(np.array([b[0], expected]) - parent[:2]) > 1.85:
            return None
        goal[1] = expected
        return 1, direction, goal

    @staticmethod
    def eligible(v, geom, status, k, i, *, plan_only=False):
        if (
            i < 0
            or (not plan_only and v.e.grip != i)
            or geom.cells[k][1] not in (1, 2, 3, 4)
            or status.ids[k] >= 0
        ):
            return False
        low = geom.below[k]
        j = status.ids[low]
        e = v.e
        under = geom.below[low]
        carrier = TABLE if under < 0 else status.ids[under]
        if j < 0 or carrier < 0 or not e.support(j, carrier) or not e.clear(j) or not e.quiet[j]:
            return False
        b = e.pos[j]
        plan = SupportSlide.correction(v, geom, status, low)
        if plan is None:
            return False
        axis, direction, _ = plan
        if set(status.issues[low]) - {"grid", "row", "gap", "layer"} or any(z & (1 << j) for z in e.on):
            return False
        if not plan_only:
            off = rel(v, i)
            if not (12.5 < -off[0] < 16.5 and abs(off[1]) < 12 and abs(off[2]) < 10):
                return False
            if axis and direction * off[1] < -6.0:
                return False
        tilt, angle = pose_angles(e.rot[[j]])
        if tilt[0] > 2.0 or abs(angle[0]) > 4.5:
            return False
        if norm(b[:2] - v.params.dynamics.base[:2]) < 155.0:
            return False
        # No ambiguous swept path past a second stock cube or a taller
        # obstacle. The adjacent completed base has its own side clearance.
        for n, x in enumerate(e.pos[:8]):
            if n in (i, j):
                continue
            dx, dy, dz = x - b
            along, across = (dy * direction, dx) if axis else (dx, dy)
            if -84.0 < along < -12.0 and abs(across) < 53 and dz > -12.0:
                return False
            if abs(dx) < 55 and abs(dy) < 65 and dz > 12.0:
                return False
        return True

    def __init__(self, v, geom, k, i, j):
        self.i = i
        self.j = j
        self.cell = geom.below[k]
        bottom = geom.below[self.cell]
        self.parent = TABLE if bottom < 0 else geom.inspect(v.e, exclude=i).ids[bottom]
        self.parent_drift = 0.0
        self.top = geom.sites[k, 2]
        self.start = v.i
        self.original = v.e.pos[:8].copy()
        self.b = self.original[j]
        self.axis, self.sign, self.dest = self.correction(
            v, geom, geom.inspect(v.e, exclude=i), self.cell
        )
        self.distance = (self.dest[self.axis] - self.b[self.axis]) * self.sign
        self.age = 0
        self.step_age = 0
        self.state = "above"
        self.approach = self.b.copy()
        self.approach[self.axis] -= 37.0 * self.sign
        self.approach[2] = max(74.0, self.b[2] + 55.0)
        self.offset = rel(v, i)
        self.yaw = 0.0 if self.axis else -pi / 2 if self.offset[1] > 0.0 else pi / 2
        self.bias = turn(bearing(v.e.hand) - face_angle(v.e.rot[i]))
        self.yaw += self.bias
        self.m = Motion()
        self.shelf = target(
            self.approach,
            self.b[2] + max(6.0, -1.0 - self.offset[2])
            if self.parent != TABLE
            else max(20.0, 11.5 - self.offset[2]),
        )
        self.lead = self.shelf[self.axis] * self.sign
        self.max_step = 0.0
        self.reason = None
        self.peak = 0.0
        self.contact = 0
        self.best = 0.0
        self.done = False
        self.out = None
        self.mu = 0.225 * (v.params.dynamics.wood + v.params.dynamics.table)
        if self.parent != TABLE:
            self.mu = 0.45 * v.params.dynamics.wood
        self.breakaway = 0.00981 * v.mass[j] * self.mu
        d = v.params.dynamics
        self.speed = float(
            0.135
            * np.clip(self.mu / 0.45, 0.73, 1.12)
            * np.clip((d.damping[1] / d.k[1]) ** 0.25, 0.91, 1.08)
        )
        if self.parent != TABLE:
            self.speed *= 0.70
        self.lag = d.delay + (d.servo_ticks + 12) / 8.0
        self.stop_distance = 0.0
        self.prev = 0.0

    def change(self, f):
        self.state = f
        self.step_age = 0

    def exit(self, v, reason):
        self.reason = reason
        self.out = v.e.pos[self.i].copy()
        self.out[self.axis] -= self.sign * 9.0
        self.change("unload")

    def act(self, v):
        self.age += 1
        self.step_age += 1
        i, j = self.i, self.j
        e = v.e
        p = e.pos[i]
        b = e.pos[j]
        force = v.side_loads.get((min(i, j), max(i, j)), 0.0)
        self.peak = max(self.peak, force)
        self.contact += int(force > 0)
        moved = (b[self.axis] - self.b[self.axis]) * self.sign
        self.best = max(moved, self.best)
        error = self.distance - moved
        z = b[2] - self.b[2]
        self.stop_distance = max(0.0, moved - self.prev) * self.lag
        self.prev = moved
        if e.grip != i:
            self.reason = "lost grasp"
            self.done = True
            return v.action(v.last, True)
        # Maintain the measured yaw of the retained cube. The pad axis
        # is transverse to the desired push, so neither pad is the pusher.
        beta = bearing(e.hand) - face_angle(e.rot[i])
        self.yaw = wrap(self.yaw + np.clip(turn(beta - self.yaw), -0.006, 0.006))
        off = rel(v, i)

        def move(pt, speed):
            tip = 0.0
            if pt[2] < 50.0:
                # The forearm can meet the folded linkage before the
                # encoder reaches its formal limit. Tilt toward the base
                # just enough to retain clearance at this grasp depth.
                q, _ = ik(v.params.dynamics.base, pt, self.yaw, -off[0], off[1], off[2])
                if q[2] > 52:
                    tip = np.radians(-min(13.0, (q[2] - 52.0) * 0.86))
            return self.m.go(v, pt, self.yaw, off, True, speed, precision=True, tip=tip)

        if self.reason is None:
            if self.parent != TABLE:
                self.parent_drift = max(
                    self.parent_drift, norm(e.pos[self.parent] - self.original[self.parent])
                )
            if self.parent_drift > 0.62:
                self.exit(v, "support underneath shifted")
            elif not e.clear(j) or not e.support(j, self.parent) or abs(z) > 0.9 or e.hand_table:
                self.exit(v, "contact guard")
            elif (
                max(pose_angles(e.rot[[j]])[0]) > 3.0
                or abs(b[1 - self.axis] - self.b[1 - self.axis]) > 1.15
            ):
                self.exit(v, "tilt or transverse drift")
            elif force > max(0.8, 11.0 * self.breakaway):
                self.exit(v, "load limit")
            elif self.best - moved > 0.55 or error < 0.0:
                self.exit(v, "brake")
            elif self.age > 328:
                self.exit(v, "budget")
        if self.state == "above":
            error_pose = norm(p - self.approach)
            if error_pose < 5.0 and self.step_age > 12:
                self.change("lower")
            elif self.step_age > 161:
                self.exit(v, "entry blocked")
            else:
                return move(self.approach, 0.54)
        if self.state == "lower":
            if norm(p - self.shelf) < 2.5 and self.step_age > 15 and max(abs(v.dq)) < 8.0:
                self.lead = p[self.axis] * self.sign
                self.change("slide")
            elif self.step_age > 80:
                self.exit(v, "unable to level")
            else:
                return move(self.shelf, 0.21)
        if self.state == "slide":
            if error < 0.32 or self.contact > 0 and error < 0.94 and error - self.stop_distance < 0.13:
                self.exit(v, "aligned")
            elif self.step_age > 135:
                self.exit(v, "stroke bound")
            else:
                gap = (b[self.axis] - p[self.axis]) * self.sign - 29.0
                step = min(0.34 if gap > 3.5 else self.speed, max(0.0, error * 0.25), 0.5)
                if force > 3.0 * self.breakaway or self.stop_distance > error:
                    step *= 0.3
                self.max_step = max(self.max_step, step)
                self.lead = min(self.dest[self.axis] * self.sign - 28.3, self.lead + step)
                goal = self.shelf.copy()
                goal[self.axis] = self.lead * self.sign
                return move(goal, 0.067)
        if self.state == "unload":
            if self.step_age > self.lag + 4 and (
                (b[self.axis] - p[self.axis]) * self.sign > 34.0 or self.step_age >= 24
            ):
                self.change("rise")
            else:
                return move(self.out, 0.16)
        if self.state == "rise":
            if p[2] > max(78.0, self.top + 24.0) or self.step_age > 72:
                self.done = True
                return v.action(v.last, True)
            return move(target(self.out, max(87.0, self.top + 33.0)), 0.32)
        raise RuntimeError(self.state)

    def record(self, v):
        return dict(
            start=self.start,
            stop=v.i,
            mechanism="support",
            parent=self.parent,
            parent_drift=self.parent_drift,
            held=self.i,
            body=self.j,
            axis=[0.0, self.sign] if self.axis else [1.0, 0.0],
            reason=self.reason,
            distance=self.distance,
            travel=float((v.e.pos[self.j, self.axis] - self.b[self.axis]) * self.sign),
            peak_side_N=self.peak,
            contact_controls=self.contact,
            max_step=self.max_step,
            nominal_static_N=self.breakaway,
            lag=self.lag,
            riders=[],
            original=self.original.tolist(),
            shift=(v.e.pos[:8] - self.original).tolist(),
        )
