"""Write-only rollout diagnostics. The teacher receives just the snapshot."""

import hashlib
from time import thread_time_ns

import numpy as np

from decision import protect, subject
from expert import Expert
from query_check import assert_same, issued_record
from scoring import WallGeometry


class Rollout:
    """Record outputs after a query. No recorded fields are passed to decide."""

    def __init__(self, *, verify_calls=False):
        # This object is exclusively an evaluator. The comparison expert
        # is never consulted to choose or change the issued action.
        self.comparison = Expert() if verify_calls else None
        self.cost_ns = []
        self.pairs = 0
        self._next_verified = None
        self._digest = hashlib.sha256()
        self.executed = 0
        self.phase = "start"
        self.age = self.failures = 0
        self.stop = None
        self.events = []
        self.audit = []
        self.pushes = []
        self.slides = []
        self.abstentions = []
        self.safeguards = []
        self.spacing_repairs = []
        self.placement_updates = []
        self.top_rechecks = []
        self.level_attempts = []
        self.settling_attempts = []
        self.seat_proofs = []
        self.i = self.cell = -1
        self.geometry = None
        self.nudge = self.slide = None
        self.goal = None
        self.neighbor = self.support = self.opposite = -1
        self.sign = 0.0
        self._checked = False
        self._press = None
        self._tap = None
        self._review = None

    def read_pad(self, v, r):
        """Accumulate a measured episode of contact from decision outputs."""
        info = r.pad
        self.nudge = info
        op = self._tap
        if op is not None:
            change = v.e.pos[:8] - op["original"]
            i = op["body"]
            shift = float(change[i, :2] @ op["axis"])
            op["peak"] = max(op["peak"], float(240.0 * max(v.pad_peak[i])))
            op["other_hits"] |= v.recent_hits & ~(1 << i)
            if v.recent_hits & (1 << i):
                op["contact_controls"] += 1
                op["first_contact"] = op["first_contact"] if op["first_contact"] is not None else v.i
            if info is None or i != info.body or tuple(op["axis"]) != info.axis:
                if not op["reason"]:
                    op["reason"] = r.reason
                op.update(
                    tick=v.i,
                    travel=shift,
                    delta=change.tolist(),
                    after=self.geometry.inspect(v.e).issues,
                )
                self.pushes.append(op)
                self._tap = None
        if info is None:
            return
        if self._tap is None:
            self._tap = dict(
                start=v.i,
                body=info.body,
                kind=info.kind,
                method=info.method,
                loaded=list(info.loaded),
                support=info.parent,
                axis=list(info.axis),
                planned=info.planned,
                peak=0.0,
                peak_step_mm=0.0,
                contact_controls=0,
                first_contact=None,
                other_hits=0,
                lag_controls=info.lag,
                breakaway_N=info.static_force,
                sd_mm=list(info.spread),
                original=v.e.pos[:8].copy().tolist(),
                before=self.geometry.inspect(v.e).issues,
                reason=None,
            )
        op = self._tap
        op["peak_step_mm"] = max(op["peak_step_mm"], info.increment)
        if info.state == "brake" and not op["reason"]:
            op["reason"] = info.reason
            op["at_brake"] = float((v.e.pos[info.body, :2] - op["original"][info.body][:2]) @ info.axis)
            op["predicted_stop_mm"] = info.braking

    def read_pressure(self, v, r):
        """Accumulate outcomes from completed control intervals, never feed them back."""
        event = r.stroke
        op = self._press
        if op:
            key = tuple(sorted((op["body"], op["held"])))
            load = v.side_loads.get(key, 0.0)
            op["contact_controls"] += int(load > 0.0)
            op["peak_side_N"] = max(op["peak_side_N"], load)
            if event is None or (event.body, r.body) != (op["body"], op["held"]):
                shift = v.e.pos[:8] - op["original"]
                op.update(
                    stop=v.i,
                    shift=shift.tolist(),
                    travel=float(shift[op["body"], :2] @ op["axis"]),
                    reason=r.reason,
                )
                self.slides.append(op)
                if op["mechanism"] in ("seam", "rider") and op["contact_controls"] > 0:
                    self._review = (op["held"], op["body"])
                self._press = None
        if event:
            if self._press is None:
                self._press = dict(
                    start=v.i,
                    body=event.body,
                    held=r.body,
                    mechanism=event.mechanism,
                    parent=event.parent,
                    axis=event.axis,
                    distance=event.distance,
                    nominal_static_N=event.static_force,
                    lag=event.lag,
                    riders=event.riders,
                    max_step=0.0,
                    contact_controls=0,
                    peak_side_N=0.0,
                    original=v.e.pos[:8].copy().tolist(),
                )
            self._press["max_step"] = max(self._press["max_step"], event.increment)

    def act(self, v):
        t = thread_time_ns()
        response = Expert().decide(v)
        self.cost_ns.append(thread_time_ns() - t)
        if self.comparison is not None:
            mirror = self.comparison.decide(v)
            assert_same(response, mirror, v.i)
            self.pairs += 1
            if not mirror.stop:
                self._next_verified = (
                    v.i,
                    issued_record(
                        mirror.phase, mirror.body, mirror.cell, mirror.action.arm, mirror.action.close
                    ),
                )
        self.observe(v, response)
        return response.action

    def mark_issued(self, at, action):
        if self.comparison is None:
            raise RuntimeError("decision check disabled")
        key = issued_record(self.phase, self.i, self.cell, action.arm, action.close)
        if self._next_verified != (at, key):
            raise ValueError(f"action changed at control {at}")
        self._next_verified = None
        self._digest.update(key)
        self.executed += 1

    def query_summary(self):
        costs = np.asarray(self.cost_ns) * 1.0e-6
        return dict(
            calls=len(costs),
            executed=self.executed,
            decision_sha256=self._digest.hexdigest(),
            fresh_comparisons=self.pairs,
            cpu_ms=np.percentile(costs, [50, 95, 99, 100]).tolist() if len(costs) else [],
            above_period=int(np.sum(costs > 1000.0 / 30.0)),
        )

    def observe(self, v, r):
        self.read_pressure(v, r)
        self.geometry = WallGeometry(v.params, v.tol)
        self.read_pad(v, r)
        # Record the first quiet check following disengagement. No
        # controller phase change or extra command is needed for logging.
        if self._review is not None:
            tool, b = self._review
            check = self.geometry.inspect(v.e, exclude=tool if v.e.grip == tool else -1)
            if v.e.settled(check.ids, v.tol.settle):
                k = (
                    check.ids.index(b)
                    if b in check.ids
                    else int(np.linalg.norm(self.geometry.sites - v.e.pos[b], axis=1).argmin())
                )
                self.audit.append((v.i, b, k, check))
                self._review = None
        self.stop = r.stop
        if self.phase != r.phase:
            self.events.append((v.i, self.phase, r.phase, r.reason, r.cell, r.body))
            self.age = 0
            self._checked = False
            self.failures += r.phase == "recover"
        else:
            self.age += 1
        self.phase = r.phase
        self.i, self.cell = r.body, r.cell
        self.goal = None
        if self.cell >= 0:
            self.goal = self.geometry.sites[self.cell].copy()
            if self.phase in ("carry", "lower", "lift", "place", "approach", "transit"):
                site = subject(
                    v, self.geometry, self.geometry.inspect(v.e, quiet=False, exclude=self.i), self.cell
                )
                self.support, self.neighbor, self.opposite, self.sign = (
                    site.support,
                    site.neighbor,
                    site.opposite,
                    site.sign,
                )
        if r.check and not self._checked:
            self.audit.append((v.i, *r.check))
            self._checked = True
        for event in r.report:
            self.safeguards.append(event)

    protect = staticmethod(protect)
