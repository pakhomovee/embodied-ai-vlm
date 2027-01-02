"""Level a tilted but firmly held loose cube on a clear patch of the table.

A base is still held throughout. This is an alternative to staging only if
the open portion of its target row has sufficient lateral clearance. Stop
on any other arm contact or displacement before considering the placement.
"""

import numpy as np

from geometry import face_angle, wrap
from motion import Motion, bearing, norm, rel, target, turn
from scoring import TABLE


def lean(rot):
    up = np.argmax(np.abs(rot[2]))
    return -14.5 * np.sign(rot[2, up]) * rot[:2, up]


def pad_floor(v):
    """Lowest measured vertex of either jaw, in mm above the tabletop."""
    return min(
        float((hull @ mat[2, :3]).min() + mat[2, 3])
        for hull, mat in zip(v.grip_hulls, (v.e.hand, v.e.finger))
    )


class LevelBase:
    @classmethod
    def prepare(cls, v, i, goal, neighbor, sign, opposite):
        e = v.e
        if e.grip != i or e.opposed_ticks < 8 or opposite >= 0 or v.remaining < 8 * 190:
            return
        off = rel(v, i)
        if not (12.6 < -off[0] < 16.3 and abs(off[1]) < 12.8 and -8.6 < off[2] < 9.0):
            return
        if pad_floor(v) - e.pos[i, 2] + 14.5 < 1.5 or v.recent_hits & ~(1 << i):
            return
        skew = lean(e.rot[i])
        if abs(skew[0]) > 2.4 or not 2.5 < abs(skew[1]) < 8.0:
            return
        point = goal.copy()
        if neighbor >= 0:
            if not e.quiet[neighbor] or not e.clear(neighbor):
                return
            extra = 6.2 + 0.2 * abs(skew[1])
            point[1] = e.pos[neighbor, 1] + sign * (29.0 + extra)
        for j, x in enumerate(e.pos):
            if i == j:
                continue
            dx, dy, dz = x - point
            if x[2] < 0:
                continue
            if -49 < dx < 75 and abs(dy) < (32.0 if j == neighbor else 36.0):
                return
            if -64 < dx < 85 and abs(dy) < 98 and dz > 30:
                return
        if norm(point[:2] - e.pos[i, :2]) > 20:
            return
        return cls(v, i, point, neighbor)

    def __init__(self, v, i, point, neighbor):
        self.start = v.i
        self.i = i
        self.neighbor = neighbor
        self.origin = v.e.pos[:8].copy()
        self.point = point
        self.lean = lean(v.e.rot[i])
        self.under = rel(v, i)
        self.aim = turn(bearing(v.e.hand) - face_angle(v.e.rot[i]))
        self.motion = Motion()
        self.age = 0
        self.settled = 0
        self.floor = 1e4
        self.ready = False
        self.reason = None
        self.first = None
        self.peak = 0.0
        self.drift = 0.0
        self.z = 22.0 + float(abs(self.lean[1])) * 0.9

    def act(self, v):
        self.age += 1
        e = v.e
        d = v.params.dynamics
        i = self.i
        delta = e.pos[i] - self.point
        skew = lean(e.rot[i])
        self.aim = wrap(
            self.aim + np.clip(turn(bearing(e.hand) - face_angle(e.rot[i]) - self.aim), -0.006, 0.006)
        )

        on = e.support(i, TABLE)
        if on and self.first is None:
            self.first = v.i
        self.peak = max(self.peak, float(v.pad_peak[i].max()) * 240.0)
        for j in range(8):
            if j != i and self.origin[j, 2] > 0:
                self.drift = max(self.drift, norm(e.pos[j] - self.origin[j]))
        # Measure the corner motion over several commands. A safe angle
        # to resume the regular landing does not itself certify placement.
        travel = max(norm(e.pos[i] - h[5][i]) for h in v.history[-4:])
        floor = pad_floor(v)
        self.floor = min(self.floor, floor)
        settled = (
            on
            and max(abs(skew)) < 1.48
            and travel < 0.55
            and abs(delta[2]) < 1.65
            and e.opposed_ticks >= 16
        )
        self.settled = self.settled + 1 if settled else 0
        if e.grip != i:
            self.reason = "grip interrupted"
        elif v.recent_hits & ~(1 << i):
            self.reason = "other contact"
        elif self.drift > 0.48:
            self.reason = "other body moved"
        elif self.peak > 19.0 or v.recent_table:
            self.reason = "contact bound"
        elif floor < 0.92:
            self.reason = "pad clearance"
        elif self.settled >= 3:
            self.ready = True
            self.reason = "level on table"
        elif self.age > 105 or norm(delta[:2]) > 23.0 or abs(skew[1]) > 9.0:
            self.reason = "angle not corrected"
        if self.reason:
            return v.action(v.last, True)
        # The contact face rotates around the finger axis. The prescribed
        # vertical travel is limited while friction loads the lower corner.
        if self.age > 8 and norm(delta[:2]) < 6.0:
            near = delta[2] < 4.5 or on
            descent = 0.12 * np.clip(0.45 / (0.225 * (d.wood + d.table)), 0.81, 1.15) if near else 0.54
            self.z = max(13.9, self.z - descent)
        return self.motion.go(
            v,
            target(self.point, self.z),
            self.aim,
            self.under,
            True,
            0.085 if self.first is not None else 0.16,
            precision=True,
        )

    def record(self, v):
        return dict(
            start=self.start,
            stop=v.i,
            body=self.i,
            neighbor=self.neighbor,
            first=self.first,
            minimum_pad_height_mm=self.floor,
            reason=self.reason,
            ready=self.ready,
            peak_jaw_N=self.peak,
            other_drift_mm=self.drift,
            initial_lean=self.lean,
            final_lean=lean(v.e.rot[self.i]),
        )
