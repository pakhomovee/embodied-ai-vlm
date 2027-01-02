"""Restore a missing supporting contact with a real spare cube.

Only the exposed outer column of a geometrically complete wall is eligible.
Probe the highest surface vertically and retreat after measured contact. A spare is never scored
as a wall member or left in the build area. No simulation controls are used.
"""

import numpy as np

from geometry import face_angle
from motion import Motion, approaches, bearing, norm, rel, target, turn
from scoring import TABLE


def candidate(v, geom, status, attempts, *, remote_only=True):
    """The guarded route needs a clear isolated spare and a single small gap."""
    if remote_only and not 1.0 < max(v.params.dynamics.sigma) < 7.0:
        return
    if (
        max(v.params.dynamics.sigma) <= 1
        or status.extra
        or -1 in status.ids
        or v.params.n >= 8
        or v.remaining < 8 * 450
        or not v.e.settled(status.ids, v.tol.settle)
    ):
        return
    wrong = [k for k, issues in enumerate(status.issues) if issues]
    if len(wrong) != 1 or status.issues[wrong[0]] != ("support",):
        return
    k = wrong[0]
    col, level = geom.cells[k]
    if level < 1 or col not in (0, len(v.params.wall) - 1) or attempts.get(k, 0) >= 3:
        return
    if remote_only and (attempts.get(k, 0) >= 2 or v.remaining < 8 * 610):
        return
    body = status.ids[k]
    low = status.ids[k - 1]
    foot = k - level
    p = v.e.pos
    if abs(p[body, 2] - p[low, 2] - 29) > 0.2 or not v.e.support(status.ids[foot], TABLE):
        return
    sign = 1 if col == 0 else -1
    base = p[status.ids[foot]]
    items = []
    for i, x in enumerate(p[:8]):
        if i in status.ids or not v.e.support(i, TABLE) or not v.e.quiet[i] or not v.e.clear(i):
            continue
        if abs(x[2] - 14.5) > 0.8 or norm(x[:2] - base[:2]) < 43:
            continue
        if remote_only and (
            np.min(np.linalg.norm(p[list(status.ids), :2] - x[:2], axis=1)) < 102.0
            or np.min(np.linalg.norm(p[8:, :2] - x[:2], axis=1)) < 120.0
            or min(norm(o[:2] - x[:2]) for j, o in enumerate(p[:8]) if j != i) < 63.0
        ):
            continue
        choices = approaches(v, i, base)
        admissible = [u for u in choices if u[2] > 0]
        if not admissible:
            continue
        cost, yaw, _ = admissible[0]
        distance = norm(x[:2] - base[:2])
        risk = max(0.0, 105 - distance) * 3.0 + max(0.0, x[0] - 235.0)
        items.append((cost + risk + 0.16 * distance, i, yaw))
    if items:
        _, i, yaw = min(items)
        return k, foot, i, yaw, sign


class ContactSeat:
    """Seat a column using the lowest point of the held cube above it."""

    def __init__(self, v, geom, plan):
        self.k, self.foot, self.i, _, sign = plan
        status = geom.inspect(v.e, exclude=self.i)
        self.ids = status.ids
        self.body = self.ids[self.k]
        self.parent = self.ids[self.k - 1]
        self.j = self.ids[self.foot]
        self.stack = [self.ids[r] for r in geom.upper[self.foot]]
        self.orig = v.e.pos[:8].copy()
        self.base = self.orig[self.j].copy()
        delta = turn(bearing(v.e.hand) - face_angle(v.e.rot[self.i]))
        self.yaw = min(
            (-np.pi / 2 + delta, np.pi / 2 + delta), key=lambda b: abs(bearing(v.e.hand) - b)
        )
        d = v.params.dynamics
        self.lag = d.delay + (d.servo_ticks + 11) / 8
        self.mu = 0.225 * (d.wood + d.table)
        self.breakaway = float(self.mu * 0.00981 * sum(v.mass[j] for j in self.stack))
        self.feed = (
            0.042
            * np.clip(self.mu / 0.45, 0.72, 1.13)
            * np.clip((d.damping[1] / d.k[1]) ** 0.25, 0.92, 1.08)
        )
        self.feed *= np.clip(4.0 / self.lag, 0.68, 1.0)
        self.m = Motion()
        self.j = self.stack[-1]
        self.top = self.orig[self.j].copy()
        self.roof = self.top[2] + 14.5
        self.start = v.i
        self.now = "rise"
        self.age = 0
        self.first = -1
        self.reason = None
        self.done = False
        self.present = 0
        self.drift = 0.0
        self.measures = []
        self.step = 0.0
        self.advance = 0.0
        self.min_gap = 1e4
        self.lowest_pad = 1e4
        self.hold = None
        self.waypoint = v.e.pos[self.i].copy()
        self.waypoint[2] = max(self.waypoint[2], self.roof + 44.0)
        xy = self.waypoint[:2] - d.base[:2]
        self.waypoint[:2] = d.base[:2] + xy * (np.clip(norm(xy), 156.0, 239.0) / max(1.0, norm(xy)))

    @staticmethod
    def viable(v, g, plan):
        k, f, i, _, _ = plan
        s = g.inspect(v.e, exclude=i)
        if (
            -1 in s.ids
            or s.issues[k] != ("support",)
            or any(not ok and j != k for j, ok in enumerate(s.valid))
        ):
            return False
        if v.e.grip != i or v.e.opposed_ticks < 8:
            return False
        off = rel(v, i)
        return 12 < -off[0] < 17 and abs(off[1]) <= 12 and -10 < off[2] < 10

    def change(self, to):
        self.age = 0
        self.now = to

    def act(self, v):
        self.age += 1
        i = self.i
        e = v.e
        if e.grip != i:
            self.reason = "lost spare"
            self.done = True
            return v.action(v.last, True)
        p = e.pos[i]
        rot = e.rot[i]
        down = 14.5 * abs(rot[2]).sum()
        gap = p[2] - down - self.roof
        offset = rel(v, i)
        self.drift = max(
            self.drift, float(np.max(np.linalg.norm((e.pos[:8] - self.orig)[list(self.ids)], axis=1)))
        )
        # Track the middle of the low edge or face. Suppress sign flips
        # when a nearly horizontal edge changes its lowest vertex.
        vertex = rot @ (-14.5 * np.clip(rot[2] / 0.105, -1.0, 1.0))
        center = self.top.copy()
        center[:2] -= np.clip(vertex[:2], -11.0, 11.0)
        center[2] = self.roof + down + 11.0
        across = norm(p[:2] - center[:2])
        support = e.support(i, self.j)
        if support and self.first < 0:
            self.first = v.i
        self.present = (
            self.present + 1 if e.support(self.body, self.parent) and e.quiet[self.body] else 0
        )

        def go(q, speed):
            return self.m.go(v, q, self.yaw, offset, True, speed, precision=True)

        if self.now in ("position", "probe"):
            self.min_gap = min(self.min_gap, gap)
            pad = min(
                float((hull @ frame[2, :3]).min() + frame[2, 3])
                for hull, frame in zip(v.grip_hulls, (e.hand, e.finger))
            )
            self.lowest_pad = min(self.lowest_pad, pad - self.roof)
            travel = max(norm(p - last[5][i]) for last in v.history[-4:])
            if self.age % 5 == 0:
                self.measures.append(
                    (v.i, self.now, gap, across, travel, max(abs(v.dq)), pad - self.roof)
                )
            if pad - p[2] + down < 1.0 or pad - self.roof < 1.4:
                self.reason = "insufficient pad clearance"
        if self.reason is None:
            if (e.touched | v.recent_hits) & ~(1 << i):
                self.reason = "arm contact"
            elif self.drift > 0.45:
                self.reason = "drift"
            elif support:
                self.reason = "top contact"
            elif self.present >= 5:
                self.reason = "restored before contact"
            elif v.i - self.start > 295 or self.age > 130:
                self.reason = "approach limit"
            elif self.now == "probe" and (across > 6.0 or gap < -0.40):
                self.reason = "probe boundary"
        if self.reason is not None:
            if self.now != "relieve":
                self.change("relieve")
                self.exit = target(p, max(self.roof + 39.0, p[2] + 10.0))
            if (gap > 12 and self.age > self.lag + 4) or self.age > 42:
                self.done = True
                return v.action(v.last, True)
            return go(self.exit, 0.23)
        if self.now == "rise":
            if p[2] > self.roof + 37.0 and self.age > 10:
                self.change("cross")
            else:
                return go(self.waypoint, 0.42)
        if self.now == "cross":
            entry = target(self.top, self.roof + 43.0)
            if self.age > 14 and norm(p - entry) < 6.0:
                self.change("position")
            else:
                return go(entry, 0.46)
        if self.now == "position":
            center[2] -= 6.0
            if across < 3.4 and 0.7 < gap < 8 and self.age > 22 and travel < 0.48:
                self.change("probe")
                self.hold = center.copy()
                self.hold[2] = p[2]
            else:
                return go(center, 0.15)
        if self.now == "probe":
            request = 0.136 if gap > 1.8 else self.feed
            limit = max(self.roof + down - 0.35, p[2] - max(0.31, 0.26 * gap))
            step = max(0.0, min(request, self.hold[2] - limit))
            self.hold[2] -= step
            self.step = max(self.step, step)
            if gap <= 1.8:
                self.advance = max(self.advance, step)
            return go(self.hold, 0.04)
        raise RuntimeError(self.now)

    def record(self, v):
        return dict(
            measurements=self.measures,
            held=self.i,
            base=self.stack[0],
            column=self.stack,
            body=self.body,
            parent=self.parent,
            start=self.start,
            stop=v.i,
            first=self.first,
            reason=self.reason,
            drift_mm=self.drift,
            max_step_mm=self.step,
            probe_mm=self.advance,
            low_mm=self.min_gap,
            pad_mm=self.lowest_pad,
            breakaway_N=self.breakaway,
            delay=self.lag,
            restored=v.e.support(self.body, self.parent),
        )
