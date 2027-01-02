"""Brief final approach while an exposed upper cube is still held.

Compute the local inverse from the measured grasp transform. Keep wrist
pitch and arm-relative roll fixed to first order. Never extrapolate a
command beyond the shared per-control and joint bounds.
"""

import numpy as np

from geometry import fk
from motion import norm, rel

AXES = np.array([[1.0, 0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, -1.0, 0.0], [0.0, 0.0, 1.0, -1.0, 0.0]])


def clearance(e, i, site):
    return float(e.pos[i, 2] - site[2] - 14.5 * (abs(e.rot[i, 2]).sum() - 1.0))


def increment(v, i, dz, dy=0.0):
    off = rel(v, i)

    def point(q):
        mat = fk(v.params.dynamics.base, q)
        return mat[:3, 3] + mat[:3, :3] @ off

    jac = np.column_stack([(point(v.q + 0.1 * b) - point(v.q - 0.1 * b)) / 0.2 for b in AXES])
    if np.linalg.cond(jac) > 130.0:
        return
    delta = np.linalg.solve(jac, [0.0, dy, dz]) @ AXES
    return delta * min(1.0, 1.0 / max(0.01, max(abs(delta))))


class SoftLanding:
    @classmethod
    def prepare(cls, v, g, k, i):
        if (
            g.cells[k][1] < 3
            or v.e.grip != i
            or v.e.opposed_ticks < 8
            or max(v.params.dynamics.sigma) <= 1.0
        ):
            return
        site = g.sites[k]
        h = clearance(v.e, i, site)
        if not -0.50 < h < 2.25 or v.remaining < 8 * 160:
            return
        # This adjusts an ongoing landing. The preceding placement already
        # had to pass its own quiet, arm-clear check. Keep every geometric
        # and support bound while measuring movement through this load.
        s = g.inspect(v.e, quiet=False, exclude=i)
        if s.ids[k] >= 0 or s.extra or not s.valid[g.below[k]]:
            return
        held = [j for j in s.ids if j >= 0]
        if s.count != len(held):
            return
        lower = h > 0.14 and max(v.params.dynamics.sigma) < 7.0 and s.count == v.params.n - 1
        if not lower:
            # Release from a tilted edge is sensitive to a pending command.
            # Preserve the grasp and issue a short hold while the native
            # drive settles. Never add pressure to an occupied interface.
            if max(abs(v.e.rot[i, 2])) > np.cos(np.deg2rad(6.0)) or h >= 1.5:
                return
        if v.recent_hits & ~(1 << i) or any(not v.e.clear(j) for j in held) or len(v.history) < 5:
            return
        displacement = max(
            float(np.max(np.linalg.norm((v.e.pos[:8] - past[5])[held], axis=1)))
            for past in v.history[-5:]
        )
        if displacement > 0.35 or np.max(np.linalg.norm(v.e.vel[held], axis=1)) > 25.0:
            return
        if not lower:
            return cls(v, site, i, held, h, 0.0, np.zeros(5))
        dz = -min(h + 0.14, 1.85)
        delta = increment(v, i, dz)
        if delta is None:
            return
        return cls(v, site, i, held, h, dz, delta)

    @classmethod
    def ease(cls, v, g, k, i, sign):
        # Before opening under lateral pressure, unweight the interface
        # while preserving the current alignment with its neighbor.
        if (
            not 1.0 < max(v.params.dynamics.sigma) < 7.0
            or v.remaining < 8 * 175
            or v.e.grip != i
            or v.e.opposed_ticks < 8
            or v.recent_hits & ~(1 << i)
            or g.cells[k][1] not in (1, 2)
        ):
            return
        site = g.sites[k]
        h = clearance(v.e, i, site)
        if not -0.3 < h < 1.3 or norm(v.e.pos[i, :2] - site[:2]) > 4.5:
            return
        previous = g.inspect(v.e, quiet=False, exclude=i)
        if previous.ids[g.below[k]] < 0 or previous.extra:
            return
        held = [j for j in previous.ids if j >= 0]
        if not held or any(not v.e.clear(j) for j in held):
            return
        delta = increment(v, i, 0.60, -0.30 * sign)
        if delta is not None:
            operation = cls(v, site, i, held, h, 0.60, delta)
            operation.dy = -0.30 * sign
            return operation

    def __init__(self, v, site, i, held, h, dz, delta):
        self.i = i
        self.site = site
        self.start = v.i
        self.before = h
        self.dz = dz
        self.dy = 0.0
        self.delta = delta
        self.first = v.last.copy()
        self.others = held
        self.origin = v.e.pos.copy()
        self.limit = v.params.dynamics.delay + 7
        self.reason = None
        self.peak = 0.0
        self.peak_drift = 0.0

    def advance(self, v):
        elapsed = v.i - self.start
        self.peak = max(self.peak, 240.0 * float(v.pad_peak[self.i].max()))
        drift = float(np.linalg.norm((v.e.pos - self.origin)[self.others], axis=1).max(initial=0.0))
        self.peak_drift = max(self.peak_drift, drift)
        if v.e.grip != self.i:
            self.reason = "lost"
        elif self.peak_drift > 0.6 or v.recent_hits & ~(1 << self.i):
            self.reason = "work moved"
        elif self.peak > 19.0:
            self.reason = "load bound"
        elif elapsed >= self.limit:
            self.reason = "command complete"
        if self.reason:
            return
        return v.action(self.first + self.delta * min(1.0, (elapsed + 1) / 4.0), True)

    def safe_open(self, v):
        return (
            v.e.grip == self.i
            and norm(v.e.pos[self.i, :2] - self.site[:2]) < 10.85
            and -0.65 < clearance(v.e, self.i, self.site) < 4.85
        )

    def record(self, v):
        return dict(
            start=self.start,
            end=v.i,
            body=self.i,
            initial_mm=self.before,
            final_mm=clearance(v.e, self.i, self.site),
            step_mm=self.dz,
            method="side relief" if self.dy else "settle" if self.dz == 0 else "descend",
            lateral_mm=self.dy,
            peak_jaw_N=self.peak,
            other_drift_mm=self.peak_drift,
            reason=self.reason,
        )
