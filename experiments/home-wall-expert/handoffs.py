"""Physical prefixes for fresh-controller takeovers and reproducible recovery trials.

No cube pose edits. Only bounded external impulses or temporary mechanical
stops for faults. A trigger is accepted from physical evidence, never elapsed
time alone. A missed trigger remains in the denominator.
"""

from dataclasses import replace

import numpy as np

from motion import norm, rel
from scoring import DWELL, TABLE

PHASES = (
    "approach",
    "descend",
    "close",
    "lift",
    "carry",
    "lower",
    "place",
    "release",
    "withdraw",
    "inspect",
    "nudge",
    "stage",
    "finish",
)
FAULTS = (
    "miss",
    "stall",
    "drop",
    "shift",
    "shift_y",
    "top_shift",
    "outward_top",
    "column_x",
    "offset_column",
    "row_shift",
    "stepped_gap",
    "shift_empty",
    "gap_empty",
    "stuck",
    "offset",
    "slide",
    "wrong",
    "loaded_x",
    "loaded_y",
    "overshoot",
    "neighbor",
    "inward",
    "inward_loaded",
)


class Prefix:
    def __init__(self, name, slot=0):
        if name not in ("reset",) + PHASES + FAULTS:
            raise ValueError(name)
        self.name = name
        self.slot = slot
        self.t = None
        self.start = None
        self.locks = []
        self.lock_log = []
        self.prefix_goal = None
        self.handoff = 0 if name == "reset" else None
        self.evidence = {}
        self.pulses = []
        self.rejected = None
        self.seen = False
        self.prepared = False
        self.no_progress = 0
        self.first = 0
        self.subset = []
        self.src = -1
        self.recent = 0
        self.arrived = False
        self.extended = False
        self.have_contact = False
        self.contact_peak = 0.0

    def actor(self):
        from telemetry import Rollout

        if self.name == "reset" or self.name in PHASES and self.name not in ("stage", "nudge"):
            return Rollout()

        # Only the setup of a deliberate fault uses the historical
        # scripted driver. It is discarded before the first teacher call.
        from fixture_driver import FixtureDriver

        if self.name == "offset_column":
            from scoring import WallGeometry

            offset = 3.75 + 0.50 * (self.slot % 3)

            class OffsetColumn(FixtureDriver):
                def act(self, v):
                    if self.geometry is None:
                        # Only the prefix actor misregisters a column. The
                        # score, plant and incoming expert keep the true grid.
                        g = WallGeometry(v.params, v.tol)
                        g.sites = g.sites.copy()
                        k = max(range(len(g.cells)), key=lambda j: len(g.upper[j]))
                        g.sites[list(g.upper[k]), 0] -= offset
                        self.geometry = g
                    return super().act(v)

            return OffsetColumn()
        if self.name not in ("inward_loaded",):
            return FixtureDriver()

        # A deliberate construction order for the fixture only. The incoming
        # teacher has the normal controller with no state from this instance.
        class ColumnFirst(FixtureDriver):
            def level_cost(self, column, level):
                return column * 10000 + level * 1000

        return ColumnFirst()

    def lock(self, w, indices):
        self.lock_log.append([w.i, None, list(indices)])
        for i in indices:
            joint = w.sim.joints[i]
            p = w.sim.arm.get_qpos()[i]
            self.locks.append((joint, joint.get_limits().copy()))
            joint.set_limits([[p - 0.0005, p + 0.0005]])

    def unlock(self, tick):
        for j, lim in self.locks:
            j.set_limits(lim)
        if self.locks:
            self.lock_log[-1][1] = tick
        self.locks.clear()

    def view(self, v):
        """A scripted prefix may deliberately choose the wrong color.

        The actual environment, target, sensor model, gate and scorer stay
        unchanged. The incoming fresh expert always receives the true scene.
        """
        if self.name != "wrong" or self.handoff is not None:
            return v
        if self.prefix_goal is None:
            wall = [list(col) for col in v.params.wall]
            # Guarantee a physically available wrong color by swapping two
            # different target cells, or using an actual spare if available.
            indices = [(j, l) for j, col in enumerate(wall) for l in range(len(col))]
            pair = next(((j, z) for j, z in indices if wall[j][z] != wall[0][0]), None)
            if pair is not None:
                j, z = pair
                wall[j][z], wall[0][0] = wall[0][0], wall[j][z]
            else:
                spare = next((c for c in v.params.colors if c != wall[0][0]), None)
                if spare is None:
                    self.rejected = "no distinct color in inventory"
                    return v
                wall[0][0] = spare
            self.prefix_goal = replace(v.params, wall=tuple(map(tuple, wall)))
        return replace(v, params=self.prefix_goal)

    def impulse(self, w, idx, direction):
        body = w.contacts.bodies[idx]
        impulse = np.asarray(direction) * body.mass
        body.add_force_at_point(impulse, body.entity.pose.p, mode="impulse")
        self.pulses.append((w.i, idx, impulse.tolist()))

    def phase_ready(self, w, a, v):
        e = v.e
        # Finish is a property of the whole wall and needs no selected
        # cube. The physical dwell counter determines eligibility.
        if a.i < 0 and self.name != "finish":
            return False
        i = a.i
        phase = self.name
        if phase != a.phase:
            return False
        if phase not in ("finish", "nudge", "stage"):
            goal = (0, w.p.n // 2, w.p.n - 1)[self.slot % 3]
            done = max((entry[3].count for entry in a.audit), default=0)
            if done < goal:
                return False
        if phase == "finish":
            return w.score.dwell >= [1, 210, 560][self.slot % 3]
        if phase == "nudge":
            return False  # Physical contact is checked in control().
        if phase == "stage":
            return e.grip == i
        if phase == "release":
            return a.age >= (1, 3, 4)[self.slot % 3] and not v.close and (e.grip == i or bool(e.on[i]))
        if phase == "withdraw":
            return e.grip < 0 and not v.close and a.age >= (0, 3, 7)[self.slot % 3] and bool(e.on[i])
        if phase == "descend":
            return e.grip < 0 and not v.close and a.age >= (0, 1, 2)[self.slot % 3]
        if phase == "inspect":
            return e.grip < 0 and e.clear(i)
        if phase == "close":
            return a.age >= (1, 2, 3)[self.slot % 3] and v.close and e.grip < 0
        if phase in ("lift", "carry", "lower", "place"):
            return (
                a.age >= (1, 4, 8)[self.slot % 3]
                and e.grip == i
                and (phase != "lift" or e.pos[i, 2] > 19)
            )
        return a.age >= (2, 5, 8)[self.slot % 3] and e.grip < 0

    def control(self, w, a, v, act):
        if self.handoff is not None:
            return act, False
        name = self.name
        e = v.e
        t = v.i
        i = a.i
        ready = False
        if i < 0 and name != "finish":
            return act, False
        if name in PHASES:
            ready = self.phase_ready(w, a, v)
        if (
            name == "stage"
            and self.start is None
            and a.phase == "lift"
            and e.grip == i
            and e.pos[i, 2] > 24
        ):
            # Script a safe diversion, then hand off with the original grasp.
            self.start = t
            self.evidence["diverted_body"] = i
            a.removing = True
        if name == "offset":
            if self.start is None and a.phase == "lower" and a.support == TABLE and e.grip == i:
                self.start = t
                self.src = i
                self.goal = a.goal.copy()
                self.dx = -4.9 if self.slot % 2 else 4.9
                a.anchor[0] += self.dx
                self.evidence.update(intended=self.dx, origin=self.goal.tolist())
            if self.start is not None:
                disp = e.pos[self.src] - self.goal
                self.evidence["actual"] = disp.tolist()
                ready = (
                    e.grip < 0
                    and e.clear(self.src)
                    and e.support(self.src, TABLE)
                    and e.close_by[self.src] > 42
                    and e.quiet[self.src]
                    and self.dx * disp[0] > 0
                    and 3.0 < abs(disp[0]) < 9.0
                    and bool(w.score.grasped & (1 << self.src))
                )
                if not ready and t - self.start > 280:
                    self.rejected = "offset landing missing"
        if name == "wrong":
            # A completed placement is observable from a released mismatch.
            for k, p in enumerate(v.params.sites()):
                for idx in range(8):
                    if (
                        v.params.colors[idx] != v.params.target[k]
                        and norm(e.pos[idx] - p) < 6.0
                        and e.on[idx]
                        and e.quiet[idx]
                        and e.clear(idx)
                        and e.close_by[idx] > 45
                        and w.score.grasped & (1 << idx)
                    ):
                        self.evidence.update(wrong_id=idx, wrong_cell=k)
                        ready = True
        if name == "miss":
            if self.start is None and a.phase == "approach" and e.hand[2, 3] > 55 and v.jaw > 28:
                self.start = t
                self.hold = v.last.copy()
            if self.start is not None:
                ready = v.jaw < 12 and e.grip < 0 and t - self.start >= 8
                act = v.action(self.hold, True)
        if name == "stall":
            if self.start is None and a.phase == "approach" and e.hand[2, 3] > 53 and a.age < 8:
                self.start = t
                self.hold = v.last.copy()
                self.initial = v.q.copy()
                self.lock(w, range(5))
            if self.start is not None:
                desired = np.asarray(act.arm) * v.params.dynamics.gain + v.params.dynamics.offset
                self.no_progress += int(max(abs(desired - self.initial)) > 3.0)
                ready = (
                    t - self.start >= 17
                    and self.no_progress >= 8
                    and max(abs(v.q - self.initial)) < 1.0
                )
                if t - self.start > 26:
                    self.unlock(t)
                    self.rejected = "stall evidence missing"
        if name == "drop":
            if (
                self.start is None
                and a.phase in ("lift", "carry")
                and e.grip == i
                and e.pos[i, 2] > 49
                and w.motor.gate.suppressed
            ):
                self.start = t
                self.hold = v.last.copy()
                self.src = i
                self.evidence["loaded_z"] = float(e.pos[i, 2])
            if self.start is not None:
                ready = t - self.start >= 5 and e.grip < 0 and v.jaw > 28
                act = v.action(self.hold, False)
        if name == "stuck":
            if self.start is None and a.phase == "release" and e.grip == i and not act.close:
                self.start = t
                self.hold = v.last.copy()
                self.src = i
                self.lock(w, [5])
            if self.start is not None:
                ready = e.grip == self.src and v.jaw_target > 36 and t - self.start >= 6 and v.jaw < 23
                act = v.action(self.hold, False)
                if t - self.start > 14:
                    self.unlock(t)
                    self.rejected = "retained grasp missing"
        if name == "stepped_gap":
            # Apply independent, bounded impulses to an exposed stack.
            # The lower and upper cubes should finish at unequal distances
            # from their neighbors. Do not edit their poses or loads.
            g = a.geometry
            heights = tuple(map(len, v.params.wall))
            depth = min(heights)
            if len(heights) != 2 or depth not in (2, 3) or max(heights) <= depth:
                self.rejected = "requires a two-column partial wall"
                return act, False
            if (
                self.start is None
                and e.grip < 0
                and a.phase == "inspect"
                and not v.close
                and not e.touched
                and not e.hand_table
            ):
                before = g.inspect(e)
                cols = (self.slot % 2, 1 - self.slot % 2)
                cells = [[g.cells.index((col, j)) for j in range(depth)] for col in cols]
                layers = [[before.ids[c] for c in group] for group in cells]
                work = layers[0] + layers[1]
                if (
                    before.count == 2 * depth
                    and all(before.valid[c] for group in cells for c in group)
                    and e.settled(work, v.tol.settle)
                    and min(e.close_by[work]) > 42.0
                    and not before.extra
                ):
                    self.start = t
                    self.hold = v.last.copy()
                    self.subset = layers[0]
                    self.all_ids = work
                    self.initial = e.pos.copy()
                    self.sign = 1.0 if cols[0] == 0 else -1.0
                    self.gap_slots = tuple(cells[cols.index(1)])
                    d = v.params.dynamics
                    mu = 0.18 * (d.wood + d.table)
                    offset = 0.98 + 0.12 * ((self.slot // 2) % 3)
                    vel = []
                    for z, b in enumerate(self.subset):
                        distance = offset + z * 0.88
                        speed = min(0.175, float(np.sqrt(2 * 9.81 * mu * distance * 0.001)))
                        self.impulse(w, b, [0.0, self.sign * speed, 0.0])
                        vel.append(speed)
                    self.evidence.update(
                        shifted=self.subset,
                        work_ids=work,
                        slots=self.gap_slots,
                        speed_m_s=vel,
                        previous=e.pos[work].tolist(),
                        initial_gaps=[before.gap[c] for c in self.gap_slots],
                    )
            if self.start is not None:
                act = v.action(self.hold, False)
                state = g.inspect(e)
                motion = self.sign * (e.pos[self.subset, 1] - self.initial[self.subset, 1])
                gaps = np.array([state.gap[c] for c in self.gap_slots])
                self.evidence.update(displacement=motion.tolist(), result_gaps=gaps.tolist())
                ready = (
                    t - self.start >= 7
                    and min(motion) > 0.35
                    and min(gaps) > 0.65
                    and max(gaps) - min(gaps) > 0.59
                    and max(gaps) < 3.8
                    and all(not set(issues) - {"gap", "empty"} for issues in state.issues)
                    and e.settled(self.all_ids, v.tol.settle)
                    and not w.motor.gate.suppressed
                    and v.remaining >= 8 * 1080
                )
                if t - self.start > 18:
                    self.rejected = "unequal supported gaps missing"
        if name == "row_shift":
            if (
                self.start is None
                and a.phase == "carry"
                and a.support == TABLE
                and a.neighbor >= 0
                and a.opposite < 0
                and i >= 0
                and e.grip == i
                and e.pos[i, 2] > 48.0
            ):
                g = a.geometry
                before = g.inspect(e, exclude=i)
                shift = []
                slots = []
                column = g.cells[a.cell][0]
                while True:
                    column += int(a.sign)
                    if not 0 <= column < len(v.params.wall):
                        break
                    k = g.cells.index((column, 0))
                    if not before.valid[k]:
                        break
                    shift.append(before.ids[k])
                    slots.append(k)
                if (
                    len(shift) >= 2
                    and shift[0] == a.neighbor
                    and all(
                        e.support(b, TABLE) and e.clear(b) and not any(mask & (1 << b) for mask in e.on)
                        for b in shift
                    )
                ):
                    self.start = t
                    self.hold = v.last.copy()
                    self.held = i
                    self.sign = a.sign
                    self.subset = shift
                    self.initial = e.pos.copy()
                    self.slots = slots
                    offset = self.sign * (e.pos[a.neighbor, 1] - g.sites[slots[0], 1])
                    distance = np.clip(4.0 + 0.30 * (self.slot % 3) - offset, 1.85, 6.0)
                    d = v.params.dynamics
                    speed = np.sqrt(2.0 * 9.81 * 0.18 * (d.wood + d.table) * distance * 0.001)
                    self.evidence.update(
                        neighbor=a.neighbor,
                        row=shift,
                        slots=slots,
                        previous=e.pos[shift].tolist(),
                        intended_mm=distance,
                    )
                    for body in shift:
                        self.impulse(w, body, [0.0, self.sign * speed, 0.0])
            if self.start is not None:
                act = v.action(self.hold, True)
                delta = self.sign * (e.pos[self.subset, 1] - self.initial[self.subset, 1])
                self.evidence["displacement"] = delta.tolist()
                state = a.geometry.inspect(e, exclude=self.held)
                ready = (
                    t - self.start >= 8
                    and e.grip == self.held
                    and min(delta) > 0.5
                    and max(delta) < 7.5
                    and all(e.quiet[b] and e.clear(b) and e.support(b, TABLE) for b in self.subset)
                    and any(not state.valid[k] for k in self.slots)
                )
                if t - self.start > 24:
                    self.rejected = "row movement or retained grip missing"
        if name in ("inward", "inward_loaded", "overshoot", "nudge"):
            # During a legitimate base delivery, knock its neighbor into
            # the vacant site. No hand pose, body pose or gate edits.
            if (
                self.start is None
                and a.phase == "carry"
                and a.support == TABLE
                and a.neighbor >= 0
                and e.grip == i
                and e.pos[i, 2] > 43
            ):
                self.start = t
                self.src = a.neighbor
                self.sign = a.sign
                self.initial = e.pos[self.src].copy()
                self.riders = [k for k in range(8) if e.support(k, self.src)]
                if name == "inward_loaded" and len(self.riders) != 1:
                    self.rejected = "missing load on neighbor"
                    return act, False
                self.evidence["riders"] = self.riders
                self.evidence["upper_before"] = [e.pos[k].tolist() for k in self.riders]
                self.held = i
                d = v.params.dynamics
                friction = 0.18 * (d.wood + d.table)
                # Isolated impulse. Aim for 2-4 mm and verify the actual displacement.
                drift_mm = 2.4 + 0.75 * (self.slot % 3)
                if name in ("nudge", "overshoot"):
                    # Account for the valid landing error before applying
                    # the impulse. A nominal push may otherwise leave a
                    # perfectly aligned neighbor and no correction to test.
                    current = self.sign * (self.initial[1] - a.goal[1]) + 29.0
                    drift_mm = float(
                        np.clip((3.6 + 0.35 * (self.slot % 3) - current) / 0.91, 1.6, 5.85)
                    )
                speed = np.sqrt(2 * 9.81 * friction * drift_mm * 0.001)
                for target in [self.src] + self.riders:
                    self.impulse(w, target, [0.0, self.sign * speed, 0.0])
            if self.start is not None and not self.arrived:
                drift = self.sign * (e.pos[self.src, 1] - self.initial[1])
                self.evidence.update(
                    neighbor=self.src,
                    direction=float(self.sign),
                    displacement=float(drift),
                    previous=self.initial.tolist(),
                    displaced=e.pos[self.src].tolist(),
                )
                ready = (
                    t - self.start >= 7
                    and 1.15 < drift < 6.0
                    and e.quiet[self.src]
                    and e.support(self.src, TABLE)
                    and e.grip == self.held
                    and e.clear(self.src)
                    and all(e.support(b, self.src) and e.clear(b) and e.quiet[b] for b in self.riders)
                )
                if ready and name in ("nudge", "overshoot"):
                    self.arrived = True
                    ready = False
                    self.goal_y = a.goal[1] - 29.0 * self.sign
                if t - self.start > 19:
                    self.rejected = "displaced neighbor or retained load missing"
            if self.arrived:
                pair = tuple(sorted((self.src, self.held)))
                force = v.side_loads.get(pair, 0.0)
                self.contact_peak = max(self.contact_peak, force)
                stroke = a.slide
                if stroke is not None and stroke.i == self.held and stroke.j == self.src:
                    if name == "overshoot" and not self.extended:
                        # Deliberate excess travel via the normal fingertip
                        # controller. Preserve the initial waypoint. The
                        # only fixture impulse was before the correction.
                        extra = 4.4
                        stroke.target[1] -= self.sign * extra
                        stroke.distance += extra
                        stroke.old += extra
                        stroke.start_lead += extra
                        stroke.lead += extra
                        self.extended = True
                        self.evidence["intended_overrun"] = extra
                    self.have_contact |= force > 0.0
                offset = self.sign * (e.pos[self.src, 1] - self.goal_y)
                moved = self.sign * (self.evidence["displaced"][1] - e.pos[self.src, 1])
                self.evidence.update(
                    mechanism="held side slide",
                    peak_side_N=self.contact_peak,
                    remaining_offset=float(offset),
                    correction=float(moved),
                )
                active = (
                    self.have_contact
                    and e.grip == self.held
                    and e.clear(self.src)
                    and e.support(self.src, TABLE)
                )
                ready = bool(
                    active
                    and (
                        name == "nudge"
                        and stroke is not None
                        and 0.18 < moved
                        and offset > 0.3
                        or name == "overshoot"
                        and self.extended
                        and offset < -2.1
                    )
                )
                if not ready and (e.grip != self.held or t - self.start > 360 or a.phase == "stage"):
                    self.rejected = "commanded correction evidence missing"
        if name in ("shift_empty", "gap_empty"):
            # The arm has just withdrawn from a row and has not started a
            # new grasp. Disturb the exposed base of the next upper cell.
            if (
                self.start is None
                and a.phase in ("approach", "transit")
                and a.support != TABLE
                and a.geometry.cells[a.cell][1] == 1
                and not v.close
                and e.grip < 0
                and not w.motor.gate.suppressed
                and e.clear(a.support)
                and e.support(a.support, TABLE)
            ):
                self.src = a.support
                self.start = t
                self.initial = e.pos[self.src].copy()
                self.origin_k = a.cell
                self.direction = (
                    np.array([-1.0, 0.0, 0.0])
                    if name == "shift_empty"
                    else np.array(
                        [
                            0.0,
                            1.0 if a.geometry.cells[a.cell][0] < len(v.params.wall) / 2 else -1.0,
                            0.0,
                        ]
                    )
                )
                speed = np.sqrt(
                    2 * 9.81 * 0.18 * (v.params.dynamics.wood + v.params.dynamics.table) * 0.0057
                )
                self.impulse(w, self.src, self.direction * speed)
            if self.start is not None:
                moved = float((e.pos[self.src] - self.initial) @ self.direction)
                self.evidence.update(
                    origin=self.initial.tolist(),
                    affected=self.src,
                    displacement=moved,
                    upper=self.origin_k,
                )
                ready = bool(
                    t - self.start >= 10
                    and moved > 1.3
                    and e.clear(self.src)
                    and e.quiet[self.src]
                    and e.grip < 0
                    and e.support(self.src, TABLE)
                    and a.geometry.inspect(e).count < w.p.n - 1
                )
                if not ready and t - self.start > 24:
                    self.rejected = "base displacement not confirmed"
                act = a.protect(v)
        if name in ("shift", "shift_y", "top_shift"):
            if (
                self.start is None
                and a.phase == "carry"
                and a.support != TABLE
                and (
                    name != "top_shift"
                    or a.geometry.cells[a.cell][1] == max(map(len, v.params.wall)) - 1
                )
                and e.grip == i
                and e.pos[i, 2] > 66
            ):
                self.start = t
                self.src = a.support
                self.initial = e.pos[self.src].copy()
                if name == "top_shift":
                    self.impulse(
                        w,
                        self.src,
                        [-np.sqrt(2.0 * 0.36 * v.params.dynamics.wood * 9.81 * 0.004), 0.0, 0.0],
                    )
                elif name == "shift_y":
                    col = a.geometry.cells[a.cell][0]
                    sign = 1 if col < len(v.params.wall) / 2 else -1
                    self.impulse(w, self.src, [0.0, sign * 0.188, 0.0])
                else:
                    self.impulse(w, self.src, [-0.21, 0.0, 0.0])
            if self.start is not None:
                shift = norm(e.pos[self.src] - self.initial)
                ready = t - self.start >= 3 and shift > 1.2 and e.grip == i
                self.evidence["displacement"] = shift
                if t - self.start > 16:
                    self.rejected = "shift evidence missing"
        if (
            name == "offset_column"
            and a.phase == "finish"
            and e.grip == -1
            and not w.motor.gate.suppressed
        ):
            ideal = w.score.g
            shifted = a.geometry.inspect(e)
            actual = ideal.inspect(e)
            k = max(range(len(ideal.cells)), key=lambda q: len(ideal.upper[q]))
            ids = [shifted.ids[q] for q in ideal.upper[k]]
            if shifted.complete and e.settled(shifted.ids, v.tol.settle):
                deviations = (ideal.sites[list(ideal.upper[k])] - e.pos[ids])[:, 0]
                self.evidence.update(
                    ids=shifted.ids,
                    neighbor=ids[0],
                    riders=ids[1:],
                    displacement=deviations.tolist(),
                    column=ideal.cells[k][0],
                    requested_offset_mm=3.75 + 0.50 * (self.slot % 3),
                    nominal_issues=actual.issues,
                    old_positions=e.pos[:8].tolist(),
                )
                ready = bool(
                    len(ids) >= 3
                    and not actual.complete
                    and actual.ids == shifted.ids
                    and min(deviations) > 1.2
                    and deviations[0] > 2.6
                    and max(deviations) < 8.0
                )
                if not ready:
                    self.rejected = "quiet offset column not confirmed"
        if name in ("slide", "loaded_x", "loaded_y", "neighbor", "outward_top", "column_x"):
            if self.start is None and a.phase == "finish" and not w.motor.gate.suppressed:
                st = a.geometry.inspect(e)
                if st.complete:
                    self.start = t
                    self.hold = v.last.copy()
                    self.initial = e.pos.copy()
                    self.evidence["ids"] = st.ids
                    self.evidence.update(before_issues=st.issues, old_positions=e.pos[:8].tolist())
                    if name in ("loaded_x", "loaded_y"):
                        k = next(
                            (
                                k
                                for k, (_, z) in enumerate(a.geometry.cells)
                                if z == 0 and len(a.geometry.upper[k]) == 2
                            ),
                            None,
                        )
                        if k is None:
                            self.rejected = "requires two-high column"
                            return act, False
                        self.subset = [st.ids[k], st.ids[k + 1]]
                        vec = [-0.167, 0, 0] if name == "loaded_x" else [0, 0.167, 0]
                    elif name == "column_x":
                        tallest = max(
                            (k for k, (_, z) in enumerate(a.geometry.cells) if z == 0),
                            key=lambda k: len(a.geometry.upper[k]),
                        )
                        self.subset = [st.ids[q] for q in a.geometry.upper[tallest]]
                        if len(self.subset) < 3:
                            self.rejected = "requires three or more cubes on one column"
                            return act, False
                        d = v.params.dynamics
                        movement = 0.0035 + 0.00035 * (self.slot % 3)
                        vec = [-np.sqrt(2 * 9.81 * 0.18 * (d.wood + d.table) * movement), 0.0, 0.0]
                        self.evidence.update(neighbor=self.subset[0], riders=self.subset[1:])
                    elif name == "outward_top":
                        tallest = max(range(len(st.ids)), key=lambda q: a.geometry.cells[q][1])
                        self.subset = [st.ids[tallest]]
                        d = v.params.dynamics
                        force = np.sqrt(2 * 9.81 * 0.36 * d.wood * (0.0034 + 0.00045 * (self.slot % 3)))
                        vec = [force, 0.0, 0.0]
                        self.evidence["top"] = st.ids[tallest]
                    elif name == "neighbor":
                        self.subset = [st.ids[-1]]
                        vec = [0, -0.167, 0]
                    else:
                        k = max(range(len(st.ids)), key=lambda j: a.geometry.cells[j][1])
                        self.subset = [st.ids[k]]
                        vec = [-0.167, 0, 0]
                    for b in self.subset:
                        self.impulse(w, b, vec)
            if self.start is not None:
                act = v.action(self.hold, False)
                moved = [norm(e.pos[x] - self.initial[x]) for x in self.subset]
                self.evidence["displacement"] = moved
                self.evidence["gate_off"] = w.motor.gate.suppressed
                ready = (
                    t - self.start >= 18
                    and min(moved) > 0.6
                    and not w.motor.gate.suppressed
                    and not a.geometry.inspect(e).complete
                )
                if t - self.start > 22:
                    self.rejected = "offset evidence missing"
        if ready:
            self.unlock(t)
            self.handoff = t
            self.evidence.update(
                phase=a.phase,
                source=i,
                cell=a.cell,
                body=e.grip,
                age=a.age,
                jaw=v.jaw,
                close=v.close,
                force=float(np.max(e.load[i]) * 240) if i >= 0 else 0.0,
                dwell=w.score.dwell,
                relative=rel(v, i).tolist() if i >= 0 else None,
                position=e.pos[i].tolist() if i >= 0 else None,
                clock=v.remaining,
            )
            required = DWELL - w.score.dwell if name == "finish" else DWELL + 8 * 120
            self.evidence["minimum_remaining_ticks"] = required
            if v.remaining < required:
                self.rejected = "fixture lacks retry or dwell time"
            return act, True
        return act, False
