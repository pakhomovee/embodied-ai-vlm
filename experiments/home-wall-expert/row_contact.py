"""Meter correction of a displaced row during the next base delivery."""

import numpy as np

from motion import norm
from nudge import HeldSlide
from scoring import TABLE, face_gap, pose_angles


class RowContact(HeldSlide):
    @classmethod
    def prepare(cls, v, g, key, i, j, sign):
        e = v.e
        if max(v.params.dynamics.sigma) < 1.0 or not 0 <= j < 8 or e.grip != i or e.opposed_ticks < 8:
            return
        site = g.sites[key]
        s = g.inspect(e, quiet=False, exclude=i)
        if s.extra or j not in s.ids:
            return
        c = g.cells[key][0]
        ids = []
        slots = []
        while True:
            c += int(sign)
            if not 0 <= c < len(v.params.wall):
                break
            k = g.cells.index((c, 0))
            idx = s.ids[k]
            if idx < 0:
                break
            if (
                not e.support(idx, TABLE)
                or not e.clear(idx)
                or not e.quiet[idx]
                or any(q & (1 << idx) for q in e.on)
            ):
                return
            ids.append(idx)
            slots.append(k)
        if len(ids) < 2 or ids[0] != j or max(pose_angles(e.rot[ids])[0]) > 1.8:
            return
        # A small common displacement can still be a valid foundation.
        # Only change the delivery if at least one existing cell is outside
        # the wall limits before this new cube is released.
        if not any(set(s.issues[k]) & {"grid", "gap", "row"} for k in slots):
            return
        delta = e.pos[ids, :2] - g.sites[slots, :2]
        error = sign * delta[:, 1]
        if not 1.4 < error[0] < 6.5 or abs(delta[:, 0]).max() > 3.45:
            return
        # Each existing seam closes before transmitting movement farther.
        gaps = [face_gap(e.pos, e.rot, a, b) for a, b in zip(ids, ids[1:])]
        lost = np.r_[0.0, np.cumsum(np.maximum(0.0, gaps))]
        request = float(error[0])
        expected = error - np.maximum(0.0, request - lost)
        if max(abs(expected)) > 2.35 or np.mean(abs(error)) - np.mean(abs(expected)) < 0.95:
            return
        if max(abs(np.diff(delta[:, 0]))) > 3.45 or max(abs(gap) for gap in gaps) > 2.6:
            return
        if norm(e.pos[i, :2] - site[:2]) > 9.0 or abs(e.pos[i, 0] - site[0]) > 3.0:
            return
        op = cls(v, i, j, site, sign, request, [])
        op.ids = ids
        op.row_slots = slots
        op.grid = g.sites[slots, :2].copy()
        op.breakaway = op.mu * 0.00981 * sum(v.mass[ids])
        op.speed /= np.sqrt(0.85 * len(ids))
        op.margin = op.speed * op.lag
        op.cross = 0.0
        op.before = delta.copy()
        return op

    def update(self, v):
        cmd, ok = super().update(v)
        e = v.e
        shift = e.pos[self.ids] - self.origin[self.ids]
        self.cross = max(self.cross, float(np.max(abs(shift[:, 0]))))
        if any(v.recent_hits & (1 << j) for j in self.ids):
            self.reason = "jaw on row"
        elif any(not v.recent_support[j] & (1 << TABLE) for j in self.ids):
            self.reason = "row lost support"
        elif self.cross > 1.65 or max(pose_angles(e.rot[self.ids])[0]) > 2.4:
            self.reason = "row drift"
        if self.reason in ("jaw on row", "row lost support", "row drift"):
            ok = False
        return cmd, ok

    def record(self, v):
        return dict(
            super().record(v),
            mechanism="held row",
            row_bodies=self.ids,
            row_slots=self.row_slots,
            peak_cross=self.cross,
            before_mm=self.before,
            after_mm=v.e.pos[self.ids, :2] - self.grid,
        )
