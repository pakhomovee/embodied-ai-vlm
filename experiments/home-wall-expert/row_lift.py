"""Separate a leveled payload from its support before closing a lateral gap.

All distances are mm. This does not move the support intentionally. Translation
is constrained to the current wrist orientation to first order. Stop lateral
advance on renewed support or a side load, even with an open gap.
"""

import numpy as np

from geometry import fk
from motion import norm, rel
from soft_land import AXES, clearance


class RowLift:
    @classmethod
    def prepare(cls, v, i, peer, sub, goal, sign):
        e = v.e
        gap = (e.pos[i, 1] - e.pos[peer, 1]) * sign - 29.0
        if (
            e.grip != i
            or e.opposed_ticks < 8
            or not e.support(i, sub)
            or v.recent_hits & ~(1 << i)
            or not 1.15 < gap < 5.25
            or v.remaining < 8 * 210
            or abs(e.pos[i, 0] - goal[0]) > 3.6
        ):
            return
        d = v.params.dynamics
        offset = rel(v, i)

        def predicted(q):
            m = fk(d.base, q)
            return m[:3, 3] + m[:3, :3] @ offset

        J = np.column_stack([(predicted(v.q + 0.1 * h) - predicted(v.q - 0.1 * h)) / 0.2 for h in AXES])
        if np.linalg.cond(J) > 100.0:
            return
        return cls(v, i, peer, sub, goal, sign, np.linalg.solve(J, np.eye(3)).T @ AXES)

    def __init__(self, v, i, peer, sub, goal, sign, L):
        self.i = i
        self.peer = peer
        self.sub = sub
        self.goal = goal.copy()
        self.sign = sign
        self.start = v.i
        self.origin = v.e.pos.copy()
        self.L = L
        self.first = v.last.copy()
        self.move = np.zeros(3)
        self.last = v.e.pos[i].copy()
        self.state = "rise"
        self.reason = None
        self.clear = 0
        self.peak = 0.0
        self.peak_vertical = 0.0
        self.shift = 0.0
        self.drift = 0.0
        self.contact = None
        self.advanced = None
        self.jaw_force = 0.0

    def step(self, v):
        e = v.e
        i = self.i
        dt = v.i - self.start
        d = v.params.dynamics
        p = e.pos[i]
        h = clearance(e, i, self.goal)
        sg = self.sign
        gap = (p[1] - e.pos[self.peer, 1]) * sg - 29.0
        force = v.side_loads.get(tuple(sorted((i, self.peer))), 0.0)
        self.peak = max(self.peak, force)
        self.jaw_force = max(self.jaw_force, float(v.pad_peak[i].max()) * 240.0)
        self.drift = max(self.drift, *[norm(e.pos[k] - self.origin[k]) for k in (self.sub, self.peer)])
        self.peak_vertical = max(h, self.peak_vertical)
        self.shift = max(self.shift, sg * (self.origin[i, 1] - p[1]))
        if e.grip != i:
            self.reason = "grip lost"
        elif dt >= 64:
            self.reason = "bounded time"
        elif self.drift > 0.55:
            self.reason = "support moved"
        elif self.jaw_force > 22.0:
            self.reason = "load bound"
        elif v.recent_hits & ~(1 << i):
            self.reason = "arm contact"
        elif h > 5.0 or abs(p[0] - self.goal[0]) > 4.8:
            self.reason = "outside approach"
        elif force > 0.025 or gap < 0.24:
            self.reason = "row reached"
        if self.reason:
            return
        speed = p - self.last
        self.last = p.copy()
        if self.state == "rise":
            # The fixed finger can remain low despite a nominal IK lift.
            # Require two distinct observations with separation before sliding.
            free = not e.support(i, self.sub) and h > 0.55
            self.clear = self.clear + 1 if free else 0
            if self.clear >= 2:
                self.advanced = v.i
                self.state = "across"
            elif dt >= d.delay + 23:
                self.reason = "stuck on support"
                return
            elif not free and h + max(0.0, float(speed[2])) * (d.delay + 2.5) < 1.3:
                self.move[2] = min(5.8, self.move[2] + 0.255)
        if self.state == "across":
            if e.support(i, self.sub) or h < 0.24:
                self.reason = "renewed support"
                return
            # Meter at most 0.22 mm per action and brake into the observed
            # gap. End on a side load instead of pushing the neighbor.
            if force > 0.005:
                self.reason = "side load"
                return
            limit = 0.22
            ydot = max(0.0, -sg * speed[1])
            forward = gap - 0.19 - min(1.25, ydot * (d.delay + 2.4))
            delta = np.clip(forward * 0.36, 0.0, limit)
            self.move[1] -= sg * delta
            self.move[0] += np.clip((self.goal[0] - p[0]) / 13.0, -0.065, 0.065)
            if abs(self.move[1]) > 5.5 or (forward < 0.12 and gap < 0.60):
                self.reason = "brake"
                return
        dq = self.move @ self.L
        if np.max(abs(dq)) > 3.4:
            self.reason = "joint travel"
            return
        return v.action(self.first + dq, True)

    def info(self, v):
        return dict(
            operation="clear support before lateral alignment",
            control=self.start,
            body=self.i,
            end=v.i,
            peer=self.peer,
            support=self.sub,
            first_across=self.advanced,
            reason=self.reason,
            peak_gap_mm=self.peak_vertical,
            travel_mm=self.shift,
            support_drift_mm=self.drift,
            peak_side_N=self.peak,
            jaw_N=self.jaw_force,
        )
