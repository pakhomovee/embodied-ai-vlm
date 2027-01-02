"""Historical wall-175 driver for reproducible scripted disturbance prefixes only.

This driver is stateful. It must never label a demonstration, run an
expert continuation or supply state to a teacher. The teacher in expert.py
does not import this module.
"""

import numpy as np

from angled import AngledStage, solution, stationary_load
from bank_clearance import account
from base_stock import candidate as rescue_candidate
from clearance import avoid, rise_arc
from column import ColumnSlide
from column import plan as column_candidate
from contact_seat import ContactSeat
from contact_seat import candidate as seating_candidate
from crown import choose as opposite_heading
from end_slide import EndPlan, EndSlide
from end_slide import plan as end_candidate
from geometry import face_angle, fk, ik, wrap
from level_base import LevelBase
from local_grip import local_error
from motion import (
    Motion,
    approaches,
    bearing,
    blocked_pick,
    norm,
    rel,
    release_offset,
    sag,
    solve,
    target,
    transverse,
    turn,
)
from near_model import proposal as safe_face
from nudge import HeldSlide, Nudge, Reseat, choose_push, row_press, upper_row_press
from pace import pressured, steady_hold
from residual import anticipate
from row_contact import RowContact
from row_lift import RowLift
from scoring import TABLE, WallGeometry, face_gap
from soft_land import SoftLanding
from staging import find_stage, riding, usable_wrist
from stock_order import urgency
from support import SupportSlide

VERSION = "wall-175"


class FixtureDriver:
    def __init__(
        self,
        *,
        experimental_seating=False,
        experimental_leveling=False,
        experimental_order=False,
        experimental_mount=False,
        experimental_row_lift=False,
    ):
        self.experimental_order = experimental_order
        self.experimental_mount = experimental_mount
        self.experimental_row_lift = experimental_row_lift
        self.angled_stock = False
        self.experimental_leveling = experimental_leveling
        # Only an isolated spare and a guarded top approach are considered
        # in normal operation. Broader eligibility is for diagnostics.
        self.experimental_seating = experimental_seating
        self.phase = "start"
        self.parked = False
        self.rise_route = None
        self.age = 0
        self.events = []
        self.attempts = {}
        self.failed_faces = {}
        self.inside = False
        self.side_bias = 0.0
        self.row_lift = None
        self.row_lift_tried = False
        self.bare_neighbor = False
        self.compact = False
        self.landing_corrections = {}
        self.adjust = np.zeros(2)
        self.alternate_heading = False
        self.early_descent = False
        self.placement_updates = []
        self.spacing_repairs = []
        self.gap_start = None
        self.approach_side = None
        self.pushes = []
        self.abstentions = []
        self.safeguards = []
        self.slides = []
        self.recent_slide = None
        self.level_attempts = []
        self.settling_attempts = []
        self.level_base = None
        self.slide = None
        self.pushed = {}
        self.reseated = {}
        self.nudge = None
        self.removing = False
        self.stop = None
        self.geometry = None
        self.motion = Motion()
        self.i = -1
        self.cell = -1
        self.yaw = 0.0
        self.prev = None
        self.held = 0
        self.lost = 0
        self.audit = []
        self.failures = 0
        self.reseats = 0
        self.wait = 0
        self.split_ticks = 0
        self.goal = None
        self.bad_count = 0
        self.last_reason = None
        self.pick_tip = 0.0
        self.release_tip = 0.0
        self.repair = False
        self.side_delivery = False
        self.crossing = 0.0
        self.base_repair = None
        self.base_attempts = set()
        self.pick_to_repair = False
        self.repair_replans = {}
        self.revalidated = {}
        self.top_rechecks = []
        self.local_tries = {}
        self.column_attempts = {}
        self.base_rescue = None
        self.rescue_attempts = {}
        self.seat_attempts = {}
        self.seat_plan = None
        self.column_plan = None
        self.seat_proofs = []

    def change(self, v, phase, reason):
        self.events.append((v.i, self.phase, phase, reason, self.cell, self.i))
        self.age = 0
        self.phase = phase
        self.good = 0
        self.prev = None
        self.motion.ready = 0

    def overflight(self, v):
        """Minimum center altitude for a rotated cube crossing installed work.

        A tilted cube can extend half its space diagonal below its center.
        Include the full upper extent of the existing body and allowance for
        the tracking error seen during the turn, independent of the jaws.
        """
        p = v.e.pos[self.i]
        direction = self.goal[:2] - p[:2]
        length2 = max(1.0, float(direction @ direction))
        top = 0.0
        for j in self.current.ids:
            if j < 0 or j == self.i:
                continue
            b = v.e.pos[j]
            if b[2] < self.goal[2] - 9.0 or b[2] < 30.0:
                continue
            # Normal carry is 39 mm above the cell. A level or gently
            # tilted hand clears a peer at that height. The extra lift is
            # needed at the steep wrist angles of the fourth level, or if
            # a taller column lies on the route to a repair.
            if b[2] < 90.0 and b[2] < self.goal[2] + 10.0:
                continue
            along = float(np.clip((b[:2] - p[:2]) @ direction / length2, 0.0, 1.0))
            if norm(b[:2] - (p[:2] + direction * along)) > 76.0:
                continue
            top = max(top, b[2] + 14.5 * abs(v.e.rot[j, 2]).sum())
        return top + 14.5 * np.sqrt(3.0) + 6.0 if top else 0.0

    def withdraw_plan(self, v, k, i):
        self.cell, self.i = k, i
        self.goal = self.geometry.sites[k].copy()
        self.yaw = bearing(v.e.hand)
        hand = v.e.hand[:3, 3]
        self.withdraw = target(hand, hand[2] + (67 if max(v.params.dynamics.sigma) > 1 else 54))
        self.withdraw[0] -= 9.0
        if max(v.params.dynamics.sigma) > 1:
            # Reserve vertical separation before the next ungrasped command.
            # During release the only motion is opening the jaw. As soon as
            # both pads are relieved, move clear in one coordinated stroke.
            self.withdraw[2] = max(hand[2] + 84.0, self.goal[2] + 89.0)
            self.withdraw[0] -= 14.0 if self.goal[2] < 59.0 else 5.0
        self.relief = target(hand, hand[2] + 3.5)
        self.relief[0] -= 8.0
        if abs(np.sin(self.yaw)) > 0.7:
            self.relief[0] += 8.0
            self.relief[1] -= 7.5 * np.sin(self.yaw)
            self.withdraw[1] -= 8.0 * np.sin(self.yaw)
            self.withdraw[0] += 7
        self.motion.trim *= 0.5

    def resume_release(self, v):
        # A partially opened jaw can still have two contacts. Use evidence
        # of an actual delivered cube before accepting a supported placement.
        if v.close or not v.history:
            return False
        e = v.e
        grip = next((h[3] for h in reversed(v.history[-36:]) if h[3] >= 0), -1)
        if grip < 0:
            return False
        p = e.pos[grip]
        dist = np.linalg.norm(self.geometry.sites - p, axis=1)
        k = int(np.argmin(dist))
        if dist[k] > 15 or v.params.colors[grip] != v.params.target[k]:
            return False
        if not e.on[grip] and e.grip != grip and not any(x[3] == grip for x in v.history[-4:]):
            return False
        self.current = self.geometry.inspect(e)
        self.withdraw_plan(v, k, grip)
        if v.jaw < 27 or e.grip == grip:
            self.change(v, "release", "resume opening")
        elif e.close_by[grip] < 46 or not e.clear(grip):
            self.withdraw[0] = min(self.withdraw[0], p[0] - 24.0)
            self.withdraw[2] = p[2] + 54
            self.change(v, "withdraw", "resume withdrawal")
        else:
            self.change(v, "inspect", "verify supported delivery")
        return True

    def blocker(self, v, status):
        # A bad lower cell may have one or more correctly colored cubes on
        # top. Take off the *highest* load on that column, stage, then replan.
        e = v.e
        g = self.geometry

        # Walk the real support chain. A displaced top can bridge two columns
        # or miss every cell radius yet still block access to a lower cube.
        def topmost(body):
            for _ in range(8):
                above = [a for a, mask in enumerate(e.on[:8]) if mask & (1 << body)]
                if not above:
                    break
                body = max(above, key=lambda a: e.pos[a, 2])
            return body

        for k, i in enumerate(status.ids):
            if i < 0 or status.valid[k] or not e.quiet[i]:
                continue
            if status.issues[k] == ("moving",):
                continue
            if status.issues[k] == ("support",) and self.wait < 8:
                continue
            blocks = [(j, status.ids[j]) for j in g.upper[k] if status.ids[j] >= 0]
            j, top = blocks[-1]
            top = topmost(top)
            if top != i or v.params.colors[i] != v.params.target[k]:
                if e.quiet[top]:
                    return j, top
        for i in status.extra:
            top = topmost(i)
            if not e.quiet[top]:
                continue
            low = int(np.argmin(np.linalg.norm(g.sites - e.pos[top], axis=1)))
            # A loose block on the floor can obstruct a landing just as
            # effectively as an extra stacked block. Prefer using it in
            # place when it has the right color for an adjacent vacancy.
            if (
                top == i
                and status.ids[low] < 0
                and g.below[low] < 0
                and v.params.colors[i] == v.params.target[low]
            ):
                continue
            return low, top
        if self.wait >= 5:
            # A displaced supply can also sit atop another loose cube away
            # from the grid, covering the last body of a required color.
            for i in range(8):
                j = topmost(i)
                if i not in status.ids and j != i and e.quiet[j]:
                    return int(np.argmin(np.linalg.norm(g.sites - e.pos[j], axis=1))), j
        return None

    @staticmethod
    def release_obstacle(e, work, source, goal, lateral=0.0):
        """Check the surface swept by the fixed and opening fingers.

        Settled wall members have other checks and cannot be silently treated
        as free stock. A displaced supply just outside the replica footprint
        can still be hit at the moment of opening.
        """
        if goal[2] > 40.0:
            return None
        choices = []
        for j, pt in enumerate(e.pos[:8]):
            if j == source or j in work or abs(pt[2] - goal[2]) > 23:
                continue
            dx, dy = pt[:2] - goal[:2]
            side = min(abs(dy), abs(dy + lateral))
            if -42.0 < dx < 80.0 and side < 22.5:
                choices.append((side + 0.10 * abs(dx), j))
        return min(choices)[1] if choices else None

    def free_end(self, v, status):
        """A gap belongs to a pair even though it is logged on the right.

        Prefer a free end that closes the gap without opening another one.
        Never extract a loaded body to correct a purely lateral problem.
        """
        g = self.geometry
        e = v.e
        ranked = []
        for k, bad in enumerate(status.issues):
            isolated_row = "row" in bad and g.cells[k][1] == 0 and max(v.params.dynamics.sigma) > 1.0
            if not ("gap" in bad or isolated_row) or set(bad) - {"row", "gap", "grid"}:
                continue
            left = g.side[k]
            if left < 0 or status.ids[left] < 0 or status.ids[k] < 0:
                continue
            for candidate, neighbor in ((left, k), (k, left)):
                i = status.ids[candidate]
                if any(bits & (1 << i) for bits in e.on) or not e.quiet[i] or not e.clear(i):
                    continue
                if set(status.issues[candidate]) - {"row", "gap", "grid"}:
                    continue
                col, z = g.cells[candidate]
                peers = [
                    other
                    for other, (cc, l) in enumerate(g.cells)
                    if z == l and abs(col - cc) == 1 and status.ids[other] >= 0
                ]
                if len(peers) != 1:
                    continue
                mate = status.ids[neighbor]
                expect = e.pos[mate, 1] + g.sites[candidate, 1] - g.sites[neighbor, 1]
                offset = expect - g.sites[candidate, 1]
                if abs(offset) > 2.7:
                    continue
                improvement = abs(e.pos[i, 1] - g.sites[candidate, 1]) - abs(offset)
                if isolated_row and "gap" not in bad:
                    d = e.pos[mate, 0] - g.sites[neighbor, 0]
                    if abs(d) > 3.0 or not status.valid[candidate]:
                        continue
                    improvement = status.row[k] - abs(d - np.clip(0.45 * d, -1.0, 1.0))
                if candidate == left and improvement > 0.35:
                    ranked.append(
                        (-improvement + self.attempts.get((candidate, i), 0) * 0.5, candidate)
                    )
        return min(ranked)[1] if ranked else None

    def level_cost(self, column, level):
        return level * 1000 + column * 2

    def choose(self, v):
        e = v.e
        cold = self.phase == "start" and v.i > 0
        if cold and self.resume_release(v):
            return
        held = e.grip
        self.seat_plan = None
        self.column_plan = None
        self.removing = False
        self.side_delivery = False
        status = self.geometry.inspect(e, exclude=held)
        self.current = status
        if np.min(e.pos[:8, 2]) < -45.0:
            # One unrecoverable loss is fatal only if it exhausts a color.
            for c in set(v.params.target):
                left = sum(
                    int(label == c and e.pos[j, 2] >= -45.0) for j, label in enumerate(v.params.colors)
                )
                if left < v.params.target.count(c):
                    self.stop = "lost required color"
                    return
        if (
            held < 0
            and self.phase in ("inspect", "nudge", "reseat", "wait")
            and not e.settled(status.ids, v.tol.settle)
        ):
            if self.phase != "wait":
                self.change(v, "wait", "quiet wall interval")
            return
        if status.complete and held < 0:
            # A fresh controller can inherit a compact, stationary hand
            # already beyond the requested clearance. Preserve that pose.
            self.parked = self.can_wait_clear(v, status, enter=True)
            self.change(v, "finish", "all present")
            return
        if held < 0 and max(v.params.dynamics.sigma) < 1 and not e.touched:
            for k, reason in enumerate(status.issues):
                if reason != ("support",) or self.reseated.get(k, 0) >= 2:
                    continue
                member = [a for a in self.geometry.upper[k] if status.ids[a] >= 0]
                if not member:
                    continue
                top = member[-1]
                body = status.ids[top]
                if len(member) > 1 and e.quiet[body]:
                    self.i = body
                    self.cell = top
                    self.goal = self.geometry.sites[top].copy()
                    self.press = Reseat(v, body)
                    self.reseated[k] = 1 + self.reseated.get(k, 0)
                    self.change(v, "reseat", "restore missing support contact")
                    return
        # Prefer one displacement of an intact column to independent
        # corrections that could destroy its internal alignment.
        column_choice = (
            column_candidate(v, self.geometry, status, self.column_attempts) if held == -1 else None
        )
        if column_choice is None and held == -1 and max(v.params.dynamics.sigma) < 9.0:
            column_choice = end_candidate(v, self.geometry, status, self.column_attempts)
        proposal = (
            None
            if column_choice
            else (
                upper_row_press(v, self.geometry, status, self.pushed)
                or row_press(v, self.geometry, status, self.pushed)
                or choose_push(v, self.geometry, status, self.pushed)
            )
        )
        if proposal is not None:
            _, candidate, push = proposal
            probe = Nudge(v, push)
            if probe.safe:
                self.cell = candidate
                self.i = push.body
                self.goal = self.geometry.sites[self.cell].copy()
                self.nudge = probe
                key = self.i, push.along
                self.pushed[key] = self.pushed.get(key, 0) + 1
                self.change(v, "nudge", push.label)
                return
            self.abstentions.append(
                dict(
                    t=v.i,
                    body=push.body,
                    cell=candidate,
                    axis=push.along,
                    method=push.kind,
                    distance=push.distance,
                    sd_mm=probe.spread.tolist(),
                    limits_mm=probe.limits.tolist(),
                    clearance_mm=probe.clearance,
                    reason="blocked knuckle"
                    if probe.clearance < 3.0
                    else "predicted free-pad uncertainty",
                )
            )
        # Select the lowest outstanding validly supported site first.
        sites = self.geometry.sites
        targets = self.geometry.p.target
        colors = v.params.colors
        cache = {}
        # A cube just outside the grid may be easy to collect now, but
        # require reaching through a tall column later. Prefer using it
        # while the wall is low if this color is needed at upper levels.
        # Spare stock need not be collected. Do not displace good work.
        priority = np.zeros(8)
        if (
            self.experimental_order
            and held < 0
            and max(v.params.dynamics.sigma) > 1
            and max(map(len, v.params.wall)) >= 3
        ):
            free = [j for j in range(8) if j not in status.ids and e.pos[j, 2] >= 0]
            needed = [k for k in range(len(targets)) if status.ids[k] < 0]
            high = [k for k in needed if self.geometry.cells[k][1] >= 2]
            if high:
                for i in free:
                    if e.pos[i, 2] > 24:
                        continue
                    need = [k for k in needed if targets[k] == colors[i]]
                    if len(need) < 2 or not any(k in high for k in need):
                        continue
                    if len(need) < sum(colors[j] == colors[i] for j in free):
                        continue
                    distance = np.linalg.norm(sites[high, :2] - e.pos[i, :2], axis=1).min()
                    priority[i] = np.clip(3.4 * (116.0 - distance), 0.0, 150.0)
        best = None
        blocked = self.blocker(v, status) if held < 0 else None
        if blocked is not None:
            k, top = blocked
            best = (-1.0e6, k, top, turn(face_angle(e.rot[top])))
            self.removing = True
        repairable = [
            k
            for k, b in enumerate(status.ids)
            if b >= 0 and not status.valid[k] and status.issues[k] != ("moving",)
        ]
        # An exposed support can also be corrected with the *next*
        # legitimate payload. This is a corrective pickup: do not load
        # the shifted support until a fresh inspection succeeds.
        corrective = set()
        if held < 0 and repairable and blocked is None and max(v.params.dynamics.sigma) > 1:
            for candidate, (col, z) in enumerate(self.geometry.cells):
                if z not in (1, 2, 3, 4) or status.ids[candidate] >= 0:
                    continue
                low = self.geometry.below[candidate]
                base = status.ids[low]
                if base < 0 or base in self.base_attempts or self.repair_replans.get(base, 0) >= 2:
                    continue
                if not any(
                    abs(self.geometry.cells[x][0] - col) <= 1 and self.geometry.cells[x][1] == z - 1
                    for x in repairable
                ):
                    continue
                if any(set(status.issues[q]) - {"gap", "row", "grid", "layer"} for q in repairable):
                    continue
                if SupportSlide.correction(v, self.geometry, status, low) is not None:
                    corrective.add(candidate)
        alternate = self.free_end(v, status) if held < 0 and repairable and blocked is None else None
        # A missed pickup can leave a required cube just beside the
        # future wall. Retry there while the space above it remains open.
        # Limit this preference to a settled cube that needs to be used.
        exposed = None
        if (
            self.phase == "recover"
            and held < 0
            and not self.removing
            and not repairable
            and self.i not in status.ids
            and self.i >= 0
            and e.quiet[self.i]
            and e.support(self.i, TABLE)
            and e.clear(self.i)
            and max(v.params.dynamics.sigma) > 1
        ):
            i = self.i
            pt = e.pos[i]
            old = np.asarray(v.params.layout.stock[i][1:3])
            free = sum(
                c == colors[i] and j not in status.ids and e.pos[j, 2] >= 0
                for j, c in enumerate(colors)
            )
            need = sum(c == colors[i] and status.ids[k] < 0 for k, c in enumerate(targets))
            gap = float(np.linalg.norm(sites[:, :2] - pt[:2], axis=1).min())
            if (
                need >= free
                and need > 1
                and 34.0 < gap < 68.0
                and norm(pt[:2] - old) > 14.0
                and e.pos[:8, 2].max() < 55.0
                and np.linalg.norm(e.pos[8:, :2] - pt[:2], axis=1).min() > 74.0
            ):
                exposed = i
        sooner = (
            urgency(v, status) if not cold and held < 0 and not self.removing and not repairable else {}
        )
        for k, (j, z) in enumerate(self.geometry.cells):
            if status.valid[k] and k != alternate:
                continue
            if (
                held < 0
                and repairable
                and k not in repairable
                and k != alternate
                and k not in corrective
            ):
                continue
            # Grow every contiguous segment from an exposed end. Building
            # its two ends first would leave a zero-clearance slot in the
            # middle. A valley below this level separates two segments.
            row = [
                c
                for r, (c, l) in enumerate(self.geometry.cells)
                if z == l
                and status.valid[r]
                and all(len(v.params.wall[w]) > z for w in range(min(c, j), max(c, j) + 1))
            ]
            if row and min(abs(c - j) for c in row) > 1 and status.ids[k] < 0 and held < 0:
                continue
            lower = self.geometry.below[k]
            if (
                lower >= 0
                and not status.valid[lower]
                and k not in corrective
                and not SupportSlide.eligible(v, self.geometry, status, k, held)
            ):
                continue
            for i, c in enumerate(colors):
                if targets[k] != c or i in status.ids and status.ids[k] != i:
                    continue
                if status.ids[k] >= 0 and i != status.ids[k]:
                    continue
                if e.pos[i, 2] < 0 or not e.quiet[i] and held != i:
                    continue
                if held != i and any(mask & (1 << i) for mask in e.on):
                    continue
                if held >= 0 and held != i:
                    continue
                if k in corrective and not SupportSlide.eligible(
                    v, self.geometry, status, k, i, plan_only=True
                ):
                    continue
                rt = self.attempts.get((k, i), 0)
                opts = approaches(v, i, sites[k], cache=cache)
                if not self.removing and not cold:
                    opts = account(v, i, opts, status, cache)
                abandoned = self.failed_faces.get(i, [])
                if abandoned:
                    opts = sorted(
                        (
                            cost + sum(165.0 for old in abandoned[-4:] if abs(wrap(ang - old)) < 0.48),
                            ang,
                            gap,
                        )
                        for cost, ang, gap in opts
                    )
                cost, yaw, gap = opts[min(rt % 3, len(opts) - 1)]
                if cost > opts[0][0] + 65:
                    cost, yaw, gap = opts[0]
                cost += rt * 17 + self.level_cost(j, z)
                if i == exposed and 1 <= rt <= 2 and gap > 2.0:
                    cost -= 450.0 / rt
                if z <= 2 and rt == 0 and gap > 3.0 and not self.removing:
                    cost -= priority[i]
                    if z < 2 and i in sooner:
                        cost -= sooner[i]
                if alternate == k:
                    cost -= 1250.0
                if k in corrective:
                    cost -= 4900.0
                if held < 0 and z == 0:
                    if self.release_obstacle(e, status.ids, i, sites[k]) is not None:
                        cost += 620.0
                if status.ids[k] == i:
                    cost -= 500
                if i in status.extra:
                    cost -= 3500.0
                    cost += 4.0 * norm(sites[k] - e.pos[i])
                if cold:
                    off = rel(v, i)
                    if 8 < -off[0] < 35 and abs(off[1]) < 12 and -6 < off[2] < 64:
                        cost -= 6000
                    if held == i:
                        cost = norm(e.pos[i] - sites[k])
                if best is None or cost < best[0]:
                    best = (cost, k, i, yaw)
        if held == -1:
            plan = column_choice
            if plan is not None:
                self.column_attempts.setdefault(plan.k, []).append((plan.spare, plan.aim))
                self.removing = True
                self.column_plan = plan
                best = (-1e7, plan.k, plan.spare, plan.aim)
        if held == -1:
            plan = seating_candidate(
                v, self.geometry, status, self.seat_attempts, remote_only=not self.experimental_seating
            )
            if plan is not None:
                bad, foot, spare, heading, _ = plan
                self.seat_attempts[bad] = self.seat_attempts.get(bad, 0) + 1
                self.seat_plan = plan
                self.removing = True
                best = (-1e7, foot, spare, heading)
        if best is None and held >= 0:
            # Nothing safe to stack under this load right now. Preserve the
            # grasp through a transfer to a verified free staging location.
            self.i = held
            self.cell = int(np.argmin(np.linalg.norm(sites - e.pos[held], axis=1)))
            self.goal = sites[self.cell].copy()
            self.removing = True
            self.origin = e.pos[held].copy()
            self.yaw = bearing(e.hand)
            self.change(v, "secure", "stage wrong or blocked load")
            return
        if best is None:
            self.wait += 1
            if self.wait > 45:
                self.stop = "no available source"
            else:
                self.change(v, "wait", "allow settling")
            return
        self.alternate_heading = False
        self.base_rescue = None
        if (
            self.experimental_mount
            and held == -1
            and not self.removing
            and not repairable
            and not v.close
            and not e.hand_table
            and min(e.close_by[:8]) > 37.0
        ):
            self.base_rescue = rescue_candidate(v, self.geometry, status, self.rescue_attempts)
        if self.base_rescue:
            plan = self.base_rescue
            self.rescue_attempts[plan.body] = plan.attempt + 1
            self.safeguards.append(
                dict(
                    operation="retrieve at mount",
                    control=v.i,
                    body=plan.body,
                    attempt=plan.attempt + 1,
                    radius=plan.radius,
                    yaw=plan.yaw,
                    tip=plan.tip,
                )
            )
            # Stage safely when the required color is not the next cell.
            self.removing = targets[best[1]] != colors[plan.body] or status.ids[best[1]] >= 0
            best = (best[0], best[1], plan.body, plan.yaw)
        self.wait = 0
        _, self.cell, self.i, self.yaw = best
        if self.i in sooner and self.geometry.cells[self.cell][1] < 2:
            self.safeguards.append(
                dict(operation="select nearby required stock", body=self.i, cell=self.cell, control=v.i)
            )
        if exposed == self.i:
            self.safeguards.append(
                dict(
                    operation="collect displaced stock early", body=self.i, cell=self.cell, control=v.i
                )
            )
        self.goal = sites[self.cell].copy()
        if held < 0 and not self.removing and self.base_rescue is None:
            obstacle = self.release_obstacle(e, status.ids, self.i, self.goal)
            if (
                obstacle is not None
                and e.quiet[obstacle]
                and not any(mask & (1 << obstacle) for mask in e.on)
            ):
                self.i = obstacle
                self.yaw = approaches(v, self.i, self.goal, cache=cache)[0][1]
                self.removing = True
        self.support = (
            TABLE if self.geometry.below[self.cell] < 0 else status.ids[self.geometry.below[self.cell]]
        )
        self.pick_to_repair = self.cell in corrective
        self.neighbor = -1
        self.opposite = -1
        for ck, id_ in enumerate(status.ids):
            dx = self.goal - sites[ck]
            if id_ >= 0 and abs(abs(dx[1]) - 29) < 0.01 and dx[2] == 0:
                if self.neighbor >= 0:
                    self.opposite = id_
                else:
                    self.neighbor = id_
                    self.sign = np.sign(dx[1])
        self.repair = self.i in status.ids
        # Snapshot the support relation before moving. Keep a deeper,
        # steadier pinch beside a loaded column. A one-tick contact gap
        # partway through closure must not change the planned grip height.
        self.bare_neighbor = self.neighbor >= 0 and not any(
            mask & (1 << self.neighbor) for mask in e.on
        )
        correction = self.landing_corrections.get((self.cell, self.i, self.support))
        self.adjust = correction.copy() if self.repair and correction is not None else np.zeros(2)
        self.crossing = self.overflight(v)
        self.side_delivery = (
            self.neighbor < 0
            and e.pos[self.i, 2] < 25
            and not self.removing
            and transverse(v, self.goal)
        )
        self.side_bias = 0.0
        if (
            held == -1
            and not self.removing
            and not self.repair
            and max(v.params.dynamics.sigma) > 1.0
            and not cold
            and not self.side_delivery
            and not self.column_plan
        ):
            risk = safe_face(v, self.i, self.yaw)
            if risk is not None:
                self.yaw, self.side_bias, detail = risk
                self.safeguards.append(detail)
        self.support_offset = None
        self.origin = e.pos[self.i].copy()
        # In a noisy approach near the reference, delay the large outward
        # opening sweep until we are above the intended supply. Do this only
        # from a clear, unloaded hand. Reopen once, before descending.
        self.compact = bool(
            not cold
            and held == -1
            and 7.0 <= max(v.params.dynamics.sigma) < 9.0
            and not e.touched
            and not e.hand_table
            and min(e.close_by[:8]) > 36.0
            and self.origin[0] > 216.0
            and self.origin[2] < 90.0
            and np.min(np.linalg.norm(e.pos[8:, :2] - self.origin[:2], axis=1)) < 121.0
        )
        self.inside = (
            bool(self.failed_faces.get(self.i))
            and norm(self.origin[:2] - v.params.dynamics.base[:2]) < 128.0
        )
        # On the 1.5× disturbance profile keep the open wrist
        # closer to loose stock. Use the same tilt through capture and
        # lift. Keep the fifth-layer delivery and any repair independent.
        self.angled_stock = (
            7.0 <= max(v.params.dynamics.sigma) < 9.0
            and self.origin[2] < 24.0
            and held < 0
            and not self.inside
            and not self.side_delivery
            and not self.repair
            and not self.removing
            and not self.column_plan
            and self.base_rescue is None
        )
        self.release_shift = 0.0
        self.reseats = 0
        if self.repair:
            self.yaw = wrap(turn(face_angle(e.rot[self.i])))
            if max(v.params.dynamics.sigma) > 1 and self.neighbor < 0 and e.pos[self.i, 2] > 55:
                options = approaches(v, self.i, self.goal, cache=cache)
                sides = [
                    (cost, ang) for cost, ang, gap in options if abs(np.cos(ang)) < 0.51 and gap > 0.0
                ]
                if sides:
                    self.yaw = min(sides)[1]
        self.motion = Motion()
        self.place_yaw = 0.0
        self.clearing = False
        self.anchor = self.goal.copy()
        self.seated = None
        self.slide = None
        self.raise_for_slide = 0.0
        self.slide_rest = False
        self.recent_slide = None
        self.contact_base = None
        self.gap_start = None
        self.row_lift = None
        self.row_lift_tried = False
        self.approach_side = None
        self.early_descent = False
        self.leveled = False
        if self.support != TABLE:
            self.anchor[:2] += 0.55 * (e.pos[self.support, :2] - self.goal[:2])
        if self.neighbor >= 0:
            # Split a large front-back offset with the existing row. The
            # fixed grid and the observed center each retain margin.
            dx = e.pos[self.neighbor, 0] - self.goal[0]
            if (
                self.support == TABLE
                and self.opposite < 0
                and 1.65 < abs(dx) < 3.0
                and not self.removing
                and max(v.params.dynamics.sigma) > 1
            ):
                self.anchor[0] += np.clip(0.45 * dx, -1.0, 1.0)
            self.anchor[1] = np.clip(
                e.pos[self.neighbor, 1]
                + self.sign
                * (28.74 if max(v.params.dynamics.sigma) > 1 or len(v.params.wall) >= 4 else 29.035),
                self.goal[1] - 1.4,
                self.goal[1] + 1.4,
            )
        if self.opposite >= 0:
            # A takeover can still encounter a hole. Align to both edges
            # before descending and keep the held cube centered throughout.
            self.anchor[1] = np.clip(
                0.5 * (e.pos[self.neighbor, 1] + e.pos[self.opposite, 1]),
                self.goal[1] - 1.25,
                self.goal[1] + 1.25,
            )
        if e.grip == self.i:
            p = e.pos[self.i]
            self.yaw = bearing(e.hand)
            err = norm(p[:2] - self.goal[:2])
            height = p[2] - self.goal[2]
            if (
                self.support == TABLE
                and self.neighbor >= 0
                and self.opposite < 0
                and err < 8
                and -2 < height < 2
                and e.support(self.i, TABLE)
                and e.clear(self.neighbor)
                and v.close
            ):
                self.seated = rel(v, self.i)
                self.change(v, "place", "resume alignment with retained load")
            elif err < 5 and -2 < height < 10 and e.support(self.i, self.support):
                self.withdraw_plan(v, self.cell, self.i)
                self.change(v, "release", "already on support")
            elif err < 10 and -1 < height < 20:
                self.change(v, "place", "resume loaded descent")
            elif err < 16 and 20 <= height < 44:
                self.change(v, "lower", "resume over support")
            elif p[2] > max(55, self.goal[2] + 22):
                self.change(v, "carry", "resume transport")
                self.yaw = turn(self.yaw - turn(face_angle(e.rot[self.i])))
            else:
                self.change(v, "secure", "retained grasp")
            return
        off = rel(v, self.i)
        if (
            9 < -off[0] < 33
            and abs(off[1]) < 12
            and -6 < off[2] < (40 if cold else 20)
            and e.hand[2, 2] < -0.78
        ):
            self.yaw = bearing(e.hand)
            self.change(v, "close" if v.close else "descend", "retained approach")
        elif v.i == 0 and e.hand[2, 3] < 55:
            self.change(v, "launch", "folded start")
        elif (
            max(v.params.dynamics.sigma) > 1
            and (
                not self.repair
                or e.hand[0, 3] > 255.0
                or norm(e.hand[:2, 3] - e.pos[self.i, :2]) > 115.0
            )
            and norm(e.hand[:2, 3] - e.pos[self.i, :2]) > 73
        ):
            self.change(v, "transit", "raise before crossing")
        else:
            self.change(v, "approach", "source")

    def reconsider_removal(self, v, *, raised):
        """Re-evaluate a missing lower support after the top is secure.

        A change in loading may have restored contact. Preserve the original
        identities and require all remaining cells to be valid before
        cancelling the removal. Avoid cycling on an intermittent contact.
        """
        e = v.e
        i = self.i
        k = self.cell
        if (
            not self.removing
            or not self.repair
            or e.grip != i
            or self.held < 4
            or e.opposed_ticks < 8
            or self.current.ids[k] != i
            or self.revalidated.get(i, 0) >= 2
        ):
            return False
        g = self.geometry
        wrong = [j for j, bad in enumerate(self.current.issues) if bad]
        if (
            len(wrong) != 1
            or self.current.issues[wrong[0]] != ("support",)
            or k not in g.upper[wrong[0]]
        ):
            return False
        if any(i != j and (mask & (1 << i)) for j, mask in enumerate(e.on)):
            return False
        state = g.inspect(e, quiet=False, exclude=i if raised else -1)
        if state.extra or any(
            not ok or j != self.current.ids[q]
            for q, (j, ok) in enumerate(zip(state.ids, state.valid))
            if q != k
        ):
            return False
        remaining = [j for j in state.ids if j >= 0 and j != i]
        if raised:
            off = rel(v, i)
            if not (12.4 < -off[0] < 16.8 and abs(off[1]) < 11.4 and abs(off[2]) < 10.2):
                return False
        elif not state.complete or not e.quiet[i] or e.touched & ~(1 << i):
            return False
        if not e.settled(remaining, v.tol.settle):
            # The tower can briefly rock as weight comes off. Keep the
            # captured top clear while the same geometry is checked again.
            if raised and v.remaining > 8 * 200 and not any(not e.clear(j) for j in remaining):
                if self.phase != "check_stack":
                    self.change(v, "check_stack", "verify after unloading top")
                return self.age < 15
            return False
        self.revalidated[i] = self.revalidated.get(i, 0) + 1
        self.top_rechecks.append(dict(t=v.i, body=i, cell=k, recovered=wrong[0], raised=raised))
        if raised:
            self.choose(v)
        else:
            self.removing = False
            self.change(v, "release", "preserve restored lower contact")
            self.withdraw_plan(v, k, i)
        return True

    def retry(self, v, why):
        self.attempts[self.cell, self.i] = self.attempts.get((self.cell, self.i), 0) + 1
        self.failures += 1
        if (
            why in ("approach stalled", "descent stalled")
            or why == "missed closure"
            and v.jaw > 23.0
            and self.age >= 14
        ):
            self.failed_faces.setdefault(self.i, []).append(self.yaw)
        self.change(v, "recover", why)
        self.yaw = bearing(v.e.hand)
        self.escape = v.e.hand[:3, 3].copy()
        self.escape[2] = max(65.0, self.escape[2] + 42)
        self.motion = Motion()

    def can_wait_clear(self, v, status, *, enter=False):
        # The outside push ends with the compact jaw already clear. On
        # moderate episodes a new folding move can sweep across the wall.
        # Rely on the same physical clearance criteria as any other hold.
        e = v.e
        if (
            not status.complete
            or not v.close
            or v.jaw > 16
            or e.grip != -1
            or e.touched
            or v.recent_hits
            or max(v.params.dynamics.sigma) >= 1
            or e.hand_table
        ):
            return False
        if min(e.close_by[list(status.ids)]) < v.tol.clear + (2.0 if enter else 0.0):
            return False
        if enter:
            if len(v.history) < 5 or max(abs(v.dq)) > 8.0:
                return False
            if any(
                not h[2] or h[3] >= 0 or max(abs(h[0] - v.last)) > 0.25 or h[6] for h in v.history[-5:]
            ):
                return False
        return True

    def protect(self, v):
        # Shoulder retreat carries the hand up before yawing across the wall.
        a = v.last.copy()
        d = v.params.dynamics
        a[1] = min(a[1], -55.0 - d.bias[1])
        a[2] = min(a[2], 14.0 - d.bias[2])
        return v.action(a, False)

    def act(self, v):
        issue = self.step_controller(v)
        if not self.stop and self.phase in (
            "launch",
            "transit",
            "approach",
            "descend",
            "close",
            "recover",
        ):
            issue, observation = avoid(v, issue)
            if observation is not None:
                self.safeguards.append(observation)
        return issue

    def step_controller(self, v):
        e = v.e
        if np.max(v.pad_peak) * 240 > 250 or not np.isfinite(v.q).all() or not np.isfinite(e.pos).all():
            self.stop = "excessive load or nonfinite state"
            return v.action(v.last, v.close)
        if self.geometry is None:
            self.geometry = WallGeometry(v.params, v.tol)
        if e.grip == -2 and v.close and self.phase not in ("release", "putaside", "withdraw"):
            # Two cubes can be held momentarily between long pads. Do not
            # alternate open/closed commands on every contact transition.
            self.split_ticks += 1
            if self.split_ticks <= 8:
                self.lost = 0
                return v.action(v.last, True)
            if self.i >= 0:
                self.retry(v, "relieve double pinch")
                self.change(v, "unwedge", "two opposed loads")
                self.split_ticks = 0
                return v.action(v.last, False)
        elif self.split_ticks and e.grip >= 0:
            self.split_ticks = max(0, self.split_ticks - 1)
        if self.phase == "unwedge":
            self.age += 1
            if v.jaw > 29 or self.age > 12:
                self.change(v, "recover", "opened after double pinch")
            return v.action(v.last, False)
        if (
            v.close
            and e.grip >= 0
            and self.i >= 0
            and e.grip != self.i
            and self.phase not in ("release", "withdraw", "putaside", "nudge", "reseat")
        ):
            # A nearby cube was actually pinched. Keep it, reassess its
            # possible uses and do not send a stale miss/reopen command.
            self.held = 0
            self.lost = 0
            self.prev = None
            self.choose(v)
            return v.action(v.last, True)
        if self.phase == "start":
            self.choose(v)
        if self.stop:
            return v.action(v.last, v.close)
        self.age += 1
        if self.phase == "depart":
            if self.age == 1:
                self.rise_route = rise_arc(v)
                if self.rise_route is not None:
                    _, direction, arc, gap = self.rise_route
                    self.safeguards.append(
                        dict(
                            operation="rise before folding",
                            control=v.i,
                            elbow_fraction=direction[2],
                            sweep=arc,
                            margin_mm=gap,
                        )
                    )
            if self.rise_route is not None:
                initial, direction, arc, _ = self.rise_route
                move = min(arc, 1.8 * self.age)
                u = v.action(initial + move * direction, True)
                if (e.hand[2, 3] > 193.0 and max(abs(v.dq)) < 12.0) or self.age > 51:
                    self.rise_route = None
                    self.choose(v)
                return u
            # Keep the empty jaw compact behind the wall until the wrist
            # is above all columns or has retracted well toward the base.
            cmd = v.last.copy()
            high = max(e.pos[:8, 2])
            if high > 75 and e.hand[2, 3] > high + 15:
                # Do not fold a high wrist down through a tall wall.
                cmd[1] = max(v.lower[1], v.last[1] - 2.4)
            else:
                cmd[1:4] = np.array([-54.0, 26.0, 86.0]) - v.params.dynamics.bias[1:4]
            if (
                (e.hand[0, 3] < 205 and e.hand[2, 3] > max(87, high + 35))
                or e.hand[2, 3] > 193
                or self.age > 34
            ):
                self.choose(v)
            return v.action(cmd, True)
        if self.phase == "reseat":
            action = self.press.act(v)
            if self.press.done:
                self.audit.append((v.i, self.i, self.cell, self.geometry.inspect(e)))
                self.choose(v)
            return action
        if self.phase == "nudge":
            n = self.nudge
            action = n.act(v)
            if n.done:
                current = self.geometry.inspect(e)
                self.pushes.append(
                    dict(
                        tick=v.i,
                        start=n.start,
                        body=n.i,
                        kind=n.push.label,
                        method=n.push.kind,
                        loaded=n.near,
                        axis=n.push.along,
                        planned=n.distance,
                        travel=n.travel,
                        peak=n.peak,
                        at_brake=n.at_brake,
                        predicted_stop_mm=n.brake_prediction,
                        stop_mm=n.travel - n.at_brake,
                        lag_controls=n.lag,
                        peak_speed_mm_s=n.peak_speed,
                        peak_step_mm=n.peak_step,
                        contact_controls=n.contact_controls,
                        first_contact=n.initial_contact,
                        support=n.support,
                        shifted_mass_g=n.mass_g,
                        breakaway_N=n.static_N,
                        mu_dynamic=n.mu_dynamic,
                        clearance_mm=n.clearance,
                        shorter_approach_mm=n.inset,
                        lower_pad=n.lower_pad,
                        sd_mm=n.spread.tolist(),
                        limits_mm=n.limits.tolist(),
                        rider_drift=n.rider_drift,
                        support_drift=n.support_drift,
                        exit_clearance=n.clearance_at_exit,
                        other_hits=n.other_hits,
                        before=self.current.issues,
                        after=current.issues,
                        delta=(e.pos[:8] - n.original[:8]).tolist(),
                        reason=n.stopped,
                    )
                )
                if n.stopped == "wrong contact":
                    self.pushed[n.i, n.push.along] = 2
                self.nudge = None
                self.audit.append((v.i, self.i, self.cell, current))
                if n.outer and self.can_wait_clear(v, current, enter=True):
                    self.parked = True
                    self.safeguards.append(
                        dict(
                            operation="wait in verified clear pose",
                            control=v.i,
                            clearance_mm=float(min(e.close_by[list(current.ids)])),
                        )
                    )
                    self.change(v, "finish", "clear at end of push")
                    return v.action(v.last, True)
                if n.outer and e.hand[0, 3] > 250 and e.hand[2, 3] < 194:
                    self.change(v, "depart", "keep jaw clear of reference")
                else:
                    self.choose(v)
            return action
        if self.phase in ("finish", "wait"):
            if self.parked:
                state = self.geometry.inspect(e)
                if self.can_wait_clear(v, state) and self.age < 145:
                    return v.action(v.last, True)
                self.parked = False
                self.change(v, "depart", "recheck after loss of clearance")
                return v.action(v.last, True)
            if self.phase == "wait" or self.age > 10 and self.age % 6 == 0:
                if not self.geometry.inspect(e).complete:
                    self.choose(v)
            return self.protect(v)
        i = self.i
        d = v.params.dynamics
        noise = max(d.sigma)
        # A low aim improves capture of loose stock at the largest
        # disturbance. Preserve the precision path for installed work.
        deep_pick = (
            self.phase in ("approach", "descend", "close")
            and noise >= 9.0
            and not self.repair
            and not self.removing
            and not self.side_delivery
            and self.origin[2] < 24.0
            and not self.inside
        )
        p = e.pos[i]
        hand = e.hand[:3, 3]
        off = rel(v, i)
        depth, side, dz = -off[0], off[1], off[2]
        slip = norm(off - self.prev) if self.prev is not None else 0.0
        self.prev = off
        self.held = self.held + 1 if e.grip == i else 0
        self.lost = self.lost + 1 if e.grip != i else 0
        yaw = bearing(e.hand)

        def rotation_error():
            if self.goal[2] > 120:
                return turn(release_offset(v, i) - self.yaw)
            return turn(yaw - face_angle(e.rot[i]) - self.yaw)

        metric = norm(p[:2] - self.goal[:2])
        act = v.action

        def go(v, *args, **kwargs):
            # At a fifth level the wrist cannot remain vertical. Pre-tilt
            # across the finger axis so the block rolls less at release.
            if self.base_rescue and self.phase in ("approach", "descend", "close"):
                kwargs["tip"] = self.base_rescue.tip
            elif self.inside and self.phase in ("approach", "descend", "close"):
                point, ang, bias = args[:3]
                q, _ = ik(d.base, point, ang, -bias[0], bias[1], bias[2], 0.0)
                kwargs["tip"] = np.radians(-min(40.0, max(1.0, (q[2] - 51.0) * 0.86)))
            elif self.side_delivery and self.phase in ("approach", "descend", "close", "lift"):
                kwargs["tip"] = np.radians(15.0)
            elif self.angled_stock and self.phase in ("approach", "descend", "close", "lift"):
                kwargs["tip"] = np.radians(-11.0)
                if self.phase in ("descend", "close"):
                    point, ang, bias = args[:3]
                    height = -4.0 if self.phase == "descend" else -6.0
                    args = (point, ang, (bias[0], bias[1], height), *args[3:])
            if self.side_bias and self.phase in ("approach", "descend", "close"):
                point, ang, bias = args[:3]
                args = (point, ang, (bias[0], self.side_bias, bias[2]), *args[3:])
            if self.column_plan and self.phase in ("approach", "descend", "close"):
                point, ang, bias = args[:3]
                args = (point, ang, (bias[0], self.column_plan.grip_y, bias[2]), *args[3:])
            if (
                self.phase in ("descend", "close")
                and noise > 1
                and not self.repair
                and not self.removing
                and self.bare_neighbor
                and self.support == TABLE
                and self.opposite < 0
            ):
                # A deep pinch can leave the pads on the table with the
                # base still in the air. Raise the nominal grip earlier,
                # allowing for the known queue before the jaws meet.
                point, ang, bias = args[:3]
                height = 2.3 if self.phase == "close" else 1.25 + min(d.delay, 5) * 0.18
                args = (point, ang, (bias[0], bias[1], bias[2] + height), *args[3:])
            return self.motion.go(v, *args, **kwargs)

        if self.held and self.phase in (
            "approach",
            "descend",
            "centerpick",
            "close",
            "recover",
        ):
            self.change(v, "secure", "captured")
            self.yaw = yaw
        if self.phase in ("column_slide", "column_contact"):
            action = self.column_op.act(v)
            if self.phase == "column_slide" and self.column_op.state == "press":
                self.change(v, "column_contact", "start measured base stroke")
            if self.column_op.done:
                op = self.column_op
                self.slides.append(op.record(v))
                self.column_plan = None
                if e.grip != i:
                    self.retry(v, "slipped during column correction")
                else:
                    checked = self.geometry.inspect(e, exclude=i)
                    self.audit.append((v.i, op.j, op.cell, checked))
                    if isinstance(op, EndSlide):
                        follow = op.next_level(v, self.geometry, checked)
                        if follow is not None:
                            plan, operation = follow
                            self.column_plan = plan
                            self.column_op = operation
                            self.cell = plan.k
                            self.column_attempts.setdefault(plan.k, []).append((plan.spare, plan.aim))
                            self.change(v, "column_slide", "close remaining upper gap")
                            return action
                    self.stage(v, "return spare after column correction")
            return action
        if self.phase == "probe_stack":
            action = self.load_probe.act(v)
            if self.load_probe.done:
                self.seat_proofs.append(self.load_probe.record(v))
                self.seat_plan = None
                if e.grip != self.i:
                    self.retry(v, "lost spare during contact repair")
                else:
                    status = self.geometry.inspect(e, exclude=i)
                    self.audit.append((v.i, self.load_probe.j, self.load_probe.foot, status))
                    self.stage(v, "put spare away after contact check")
            return action
        if self.phase == "base_repair":
            op = self.base_repair
            cmd = op.act(v)
            if op.done:
                self.slides.append(op.record(v))
                self.base_repair = None
                if e.grip != self.i:
                    self.retry(v, "lost during support alignment")
                    return act(v.last, True)
                checked = self.geometry.inspect(e, exclude=i)
                self.audit.append((v.i, op.j, op.cell, checked))
                self.current = checked
                self.motion = Motion()
                if (
                    checked.valid[op.cell]
                    and all(valid or j < 0 for j, valid in zip(checked.ids, checked.valid))
                    and checked.ids[op.cell] == op.j
                    and e.settled(checked.ids, v.tol.settle)
                    and p[2] > 65
                ):
                    self.anchor = self.goal.copy()
                    self.anchor[:2] += 0.55 * (e.pos[op.j, :2] - self.goal[:2])
                    self.yaw = turn(yaw - turn(face_angle(e.rot[i])))
                    self.pick_to_repair = False
                    self.change(v, "carry", "verified repaired support")
                else:
                    self.stage(v, "support still out of tolerance")
            return cmd
        if (
            self.phase in ("lift", "secure", "carry", "lower", "place", "seat", "level", "check_stack")
            and self.lost
        ):
            if self.lost >= 3 or slip > 10:
                self.retry(v, "lost grip")
            else:
                return act(v.last, True)
        if self.phase == "check_stack":
            if not self.reconsider_removal(v, raised=True):
                self.stage(v, "support not verified after unloading")
            return act(v.last, True)
        if self.phase in ("carry", "lower", "place", "seat", "level") and self.support != TABLE:
            # Support may be knocked aside during another grasp or while
            # carrying. Never open over the old, now-empty site.
            base = e.pos[self.support]
            error = base - (self.goal - [0.0, 0.0, 29.0])
            if (
                self.phase == "carry"
                and (
                    self.pick_to_repair
                    or error[0] < -2.8
                    or abs(error[1]) > 1.1
                    or not self.current.valid[self.geometry.below[self.cell]]
                )
                and self.support not in self.base_attempts
                and SupportSlide.eligible(
                    v, self.geometry, self.geometry.inspect(e, exclude=i), self.cell, i
                )
            ):
                self.base_attempts.add(self.support)
                self.base_repair = SupportSlide(v, self.geometry, self.cell, i, self.support)
                self.change(v, "base_repair", "align support with held upper cube")
                return act(v.last, True)
            if self.phase == "carry" and self.pick_to_repair:
                self.repair_replans[self.support] = 1 + self.repair_replans.get(self.support, 0)
                self.pick_to_repair = False
                self.stage(v, "no safe corrective grip")
                return act(v.last, True)
            if norm(error) > 4.5 or abs(error[2]) > 2:
                self.stage(v, "moved support")
                return act(v.last, True)
            if norm(error[:2]) > 0.35 and self.phase == "carry":
                self.anchor[0] = self.goal[0] + 0.72 * error[0]
                if self.neighbor < 0:
                    self.anchor[1] = self.goal[1] + 0.72 * error[1]
        if self.phase == "launch":
            congested = self.current.count > 0
            if self.age > 25 or hand[2] > (110 if congested else 62):
                self.change(v, "transit" if noise > 1 else "approach", "above stock")
            else:
                a = v.last.copy()
                if congested:
                    # Keep the moving pad within the folded footprint as it
                    # passes any existing work in a cold start.
                    a[1:4] = np.array([-49.0, 17.0, 94.0]) - d.bias[1:4]
                    if self.age <= 7:
                        a[2] = max(v.last[2] - 1.5, a[2])
                else:
                    a[1:4] = np.array([-34.0, 20.0, 86.0]) - d.bias[1:4]
                return act(a, congested and e.grip < 0 and e.touched == 0)
        if self.phase == "transit":
            # Crossing between supply banks at large radius sweeps the open
            # moving finger through the reference wall. Fold first, then pan.
            q, _, _ = solve(d.base, target(p, p[2] + 53), self.yaw, (-21.0, 0.0, 1.0), 90.0)
            a = q + sag(v.gravity) - d.bias
            a[1:4] = np.array([-52.0, 27.0, 86.0]) - d.bias[1:4]
            if self.age < 7 and hand[2] < 85:
                a[0] = v.last[0]
                a[4] = v.last[4]
            if self.age >= 12 and abs(q[0] - v.q[0]) < 12 and abs(q[4] - v.q[4]) < 22 or self.age > 69:
                self.change(v, "approach", "above supply sector")
            else:
                if self.compact and (min(e.close_by[:8]) < 33.0 or e.touched or e.hand_table):
                    self.compact = False
                return act(
                    a,
                    self.compact
                    or self.age >= 5
                    and self.age < 15
                    and hand[2] > 88
                    and abs(q[0] - v.q[0]) > 27,
                )
        if self.phase == "recover":
            if self.age > 30 or self.age > 7 and hand[2] > 49 and v.jaw > 30:
                self.choose(v)
                return act(v.last, False)
            return go(v, self.escape, self.yaw, (0, 0, 0), False, 0.6)
        if self.phase == "centerpick":
            dest = p.copy()
            dest[:2] -= np.array([np.cos(self.yaw), np.sin(self.yaw)]) * 17.2
            dest[2] += 2.0
            dist = norm(hand - dest)
            self.good = self.good + 1 if dist < 2.0 and max(abs(v.dq)) < 4.0 else 0
            if self.good >= 3 or self.age > 55 and dist < 3.6:
                self.grip_point = p.copy()
                self.change(v, "close", "align on fixed pad")
            elif self.age > 83:
                self.retry(v, "recenter high pick")
                return act(v.last, False)
            else:
                return go(v, dest, self.yaw, (0, 0, 0), False, 0.125, precision=True)
        if self.phase in ("approach", "descend") and not self.repair and not self.removing:
            trapped = blocked_pick(v, i, self.phase == "approach")
            if trapped:
                self.safeguards.append(
                    dict(operation="unload obstructed pickup", control=v.i, body=i, **trapped)
                )
                self.failed_faces.setdefault(i, []).append(self.yaw)
                self.retry(v, "blocked pickup")
                return go(v, self.escape, self.yaw, (0, 0, 0), False, 0.55)
        if self.phase in ("approach", "descend"):
            face = turn(face_angle(e.rot[i]) - self.yaw)
            if not e.touched & (1 << i):
                self.yaw = wrap(self.yaw + np.clip(face, -0.055, 0.055))
            pitch = abs(wrap(self.yaw - yaw))
            if self.column_plan:
                side -= self.column_plan.grip_y
            elif self.side_bias:
                side -= self.side_bias
            task_noisy = noise > 1 and not self.repair
            pd = 25.0 if noise < 7 else 26.0
            high_repair = self.repair and p[2] > 68.0
            target_depth = 29.0 if high_repair else (pd if task_noisy else 21.0)
            xy = np.hypot(depth - target_depth, side)
            if self.phase == "approach":
                if self.compact:
                    near_body = min(e.close_by[:8]) < 36 or e.touched or e.hand_table
                    positioned = xy < 23 and pitch < 0.38 and 28 < dz < 82
                    if near_body or positioned or self.age > 32:
                        self.compact = False
                        self.safeguards.append(
                            dict(
                                control=v.i,
                                operation="open over source",
                                xy=xy,
                                age=self.age,
                                clearance=float(min(e.close_by[:8])),
                            )
                        )
                    else:
                        return go(
                            v, target(p, p[2] + 62.0), self.yaw, (-target_depth, 0.0, 1.0), True, 0.82
                        )
                if high_repair and self.age >= 13 and norm(hand[:2] - p[:2]) < 39 and pitch < 0.31:
                    self.change(v, "descend", "high approach")
                    return go(v, p.copy(), self.yaw, (-target_depth, 0.0, 3.0), False, 0.19)
                near = xy < 12 and pitch < 0.33 and -6 < dz < 31 and v.jaw > 27
                ready = xy < 7 and pitch < 0.16 and 25 < dz < 61 and v.jaw > 33
                self.good = self.good + 1 if ready else 0
                if (
                    near
                    or self.good >= 3
                    or (self.age > 40 and pitch < 0.28 and xy < 20 and v.jaw > 30)
                ):
                    self.change(v, "descend", "above source")
                elif self.age > 100:
                    self.retry(v, "approach stalled")
                    return act(v.last, False)
                else:
                    radius = norm(p[:2] - d.base[:2])
                    hover = 34.0 if self.angled_stock else 46.0
                    h = p[2] + max(15.0, hover - min(31.0, 0.94 * max(0.0, 128.0 - radius)))
                    if self.inside:
                        h = min(h, p[2] + 7.5)
                    return go(v, target(p, h), self.yaw, (-target_depth, 0, 1.0), False, 0.9)
            if self.phase == "descend":
                near = 10.5 < depth < 33 and abs(side) < 12 and -8 < dz < 10 and pitch < 0.39
                if (
                    noise > 1
                    and 8 < depth < (44 if noise >= 7 else 47 if task_noisy else 37)
                    and abs(side) < 15
                    and -10 < dz < (27 if noise >= 7 else 17)
                    and pitch < 0.47
                ):
                    near = True
                if (
                    noise >= 7
                    and self.age > 15
                    and abs(side) < 18
                    and -10 < dz < 28
                    and pitch < 0.52
                    and 5 < depth < 50
                ):
                    near = True
                if high_repair and 15 < depth < 40 and -2 < dz < 14 and abs(side) < 10:
                    near = True
                if (
                    task_noisy
                    and 1.0 < noise < 7
                    and self.age > 4
                    and xy < 19
                    and -12 < dz < 39
                    and pitch < 0.53
                ):
                    near = True
                if noise >= 7 and not self.repair and self.age >= 1:
                    aim = p.copy()
                    aim[2] += 1.0
                    q, _, _ = solve(
                        d.base,
                        aim,
                        self.yaw,
                        (-20.0, self.side_bias, 2.5),
                        min(94.0, v.upper[3] + d.bias[3] - 1.0),
                    )
                    desired = q + sag(v.gravity) - d.bias
                    issued = np.clip(desired, v.last - v.cap * 2, v.last + v.cap * 2).clip(
                        v.lower, v.upper
                    )
                    forecast = fk(d.base, anticipate(v, issued, 4))
                    future = forecast[:3, :3].T @ (p - forecast[:3, 3])
                    poised = (
                        (8 if deep_pick else 10) < -future[0] < 36
                        and abs(future[1] - self.side_bias) < 12
                        and (-12 if deep_pick else -9) < future[2] < 15
                    )
                    near = (poised and -13 < dz < 50 and xy < 40 and pitch < 0.48) or (
                        near and self.age > 20
                    )
                if near and self.age >= 1 and self.repair and noise < 1 and p[2] > 29:
                    self.change(v, "centerpick", "wait for wrist alignment")
                    return act(v.last, False)
                if near and self.age >= 1:
                    self.change(v, "close", "within pads")
                elif self.age > 37 or xy > 48 and self.age > 13:
                    self.retry(v, "descent stalled")
                    return act(v.last, False)
                else:
                    return go(
                        v,
                        p.copy(),
                        self.yaw,
                        (
                            -target_depth,
                            0.0,
                            -3.0
                            if deep_pick
                            else 3.0
                            if noise >= 7 or task_noisy or high_repair
                            else 0.65,
                        ),
                        False,
                        0.18 if high_repair else 0.47,
                        precision=high_repair and noise < 1,
                    )
        if self.phase == "close":
            if self.column_plan:
                side = off[1] - self.column_plan.grip_y
            if self.age == 0 or not hasattr(self, "grip_point"):
                self.grip_point = p.copy()
            # At full opening, opposed contact usually arrives six controls
            # after the close request. Track a loose cube as the jaw reaches
            # it, with a capped shift. Keep wall repairs on their own path.
            track = 1 < noise < 7 and not self.repair and not self.removing and self.origin[2] < 24.0
            still_inside = v.jaw > 15.0 and abs(side) < 32 and -8 < depth < 58
            if (
                self.age >= 18
                or self.age > 5
                and v.jaw < 12
                or self.age >= (7 if track and still_inside else 3)
                and (abs(side) > 25 or depth < 1 or depth > 48)
            ):
                self.retry(v, "missed closure")
                return act(v.last, False)
            if track:
                shift = p[:2] - self.grip_point[:2]
                size = norm(shift)
                if abs(side) <= 26 and abs(p[2] - self.grip_point[2]) <= 14 and size < 34:
                    self.grip_point[:2] += 0.85 * shift * min(1.0, 5.0 / max(0.1, size))
            elif norm(p - self.grip_point) < 16:
                self.grip_point[:2] += 0.35 * (p[:2] - self.grip_point[:2])
            high = 1 < noise < 7 and not self.repair
            closing_depth = (
                max(16.0, 23.0 - 1.45 * self.age) if high else max(15.2, 19.0 - 1.35 * self.age)
            )
            if self.repair and p[2] > 29 and noise < 1:
                return act(v.last, True)
            if self.repair and p[2] > 68:
                closing_depth = max(15.2, 23.0 - 1.35 * self.age)
                return go(v, self.grip_point, self.yaw, (-closing_depth, 0.0, 3.0), True, 0.27)
            return go(
                v,
                self.grip_point,
                self.yaw,
                (
                    -closing_depth,
                    0.0,
                    -5.0 if track or deep_pick else 2.1 if noise >= 7 or high else 0.9,
                ),
                True,
                0.35 if high else 0.32,
            )
        if self.phase == "secure":
            if self.held >= 4 and (slip < 1.0 or self.age >= 9):
                if self.reconsider_removal(v, raised=False):
                    return act(v.last, False)
                h = max(68.0, self.goal[2] + 35.0, p[2] + 31.0, self.crossing + 10.0)
                self.high = target(p, h)
                reach = p[:2] - d.base[:2]
                rr = max(1.0, norm(reach))
                self.high[:2] = d.base[:2] + reach * np.clip(rr, 146.0, 249.0) / rr
                self.yaw = yaw
                self.change(v, "lift", "opposed load")
            elif self.age > 70:
                self.retry(v, "intermittent grip")
                return act(v.last, True)
            else:
                return act(v.last, True)
        if self.phase == "lift":
            if p[2] > self.high[2] - 9 and self.age >= 5:
                if self.column_plan:
                    method = EndSlide if isinstance(self.column_plan, EndPlan) else ColumnSlide
                    self.column_op = method.prepare(v, self.geometry, self.column_plan)
                    if self.column_op:
                        self.change(v, "column_slide", "align column with carried spare")
                    else:
                        self.column_plan = None
                        self.stage(v, "insufficient column clearance")
                    return act(v.last, True)
                if self.seat_plan:
                    if ContactSeat.viable(v, self.geometry, self.seat_plan):
                        self.load_probe = ContactSeat(v, self.geometry, self.seat_plan)
                        self.change(v, "probe_stack", "restore missing lower contact")
                    else:
                        self.seat_plan = None
                        self.stage(v, "unsafe spare contact")
                    return act(v.last, True)
                if self.removing:
                    if self.reconsider_removal(v, raised=True):
                        return act(v.last, True)
                    self.stage(v, "clear blocking layer")
                    return act(v.last, True)
                self.change(v, "carry", "vertical clearance")
                self.yaw = wrap(yaw - turn(face_angle(e.rot[i])))
                self.yaw = turn(self.yaw)
                if self.side_delivery:
                    self.yaw += np.pi / 2 * (1 if np.sin(yaw) > 0 else -1)
                    # A near-diagonal tilt may tip over the other edge
                    # when the pads separate. Use the opposite side only
                    # when the measured retained grasp makes it safer.
                    option = opposite_heading(v, i, self.goal, self.yaw)
                    if option is not None:
                        self.yaw, reason = option
                        self.alternate_heading = True
                        self.safeguards.append(reason)
            elif self.age > 130:
                if self.reseats > 0:
                    self.stage(v, "recover stalled lift")
                    return act(v.last, True)
                self.reseats += 1
                self.high[:2] = v.params.layout.copy
                self.high[2] = min(max(145.0, self.crossing + 9.0), self.high[2])
                self.change(v, "lift", "pull toward reachable radius")
                return act(v.last, True)
            else:
                return go(v, self.high, self.yaw, off, True, 0.44, precision=True)
        if self.phase == "carry":
            # A small lateral bias is recoverable through the measured
            # grasp transform. Keep more overlap when high or when either
            # side of the jaw would overhang a neighboring column.
            if self.age <= 3 and riding(e, i):
                self.stage(v, "set down supported pair")
                return act(v.last, True)
            limit = 10.0
            if noise > 1 and 13.5 < depth < 15.5 and e.grip == i and slip < 0.8:
                limit = 14.1 if self.goal[2] < 85 else 12.0
            if self.age < 3 and (
                abs(side) > limit
                or depth < 12
                or depth > 17.5
                or abs(off[2]) > 10.5
                or (self.neighbor >= 0 and side * self.sign > 7.0)
            ):
                # A corner pinch rolls when unloaded, potentially hitting two columns.
                # Seat it on a free area rather than carrying it over the construction.
                self.stage(v, "insufficient face overlap")
                return act(v.last, True)
            self.yaw = wrap(self.yaw + np.clip(rotation_error(), -0.012, 0.012))
            wanted = target(self.goal, max(self.goal[2] + 39.0, self.crossing + 8.0))
            if self.neighbor >= 0 and self.opposite < 0:
                wanted[1] += self.sign * 5
                if self.support == TABLE:
                    intrusion = self.sign * (e.pos[self.neighbor, 1] - self.goal[1]) + 29.0
                    if 1.25 < intrusion < 5.8:
                        # Anchor the descent to the newly observed side, so
                        # the incoming block is level before it applies force.
                        wanted[1] = e.pos[self.neighbor, 1] + self.sign * 34.0
            metric = norm(p[:2] - wanted[:2])
            self.good = (
                self.good + 1 if metric < 4 and abs(p[2] - wanted[2]) < 6 and norm(e.vel[i]) < 40 else 0
            )
            early = (
                49 <= self.age <= 85
                and metric < 7.0
                and abs(p[2] - wanted[2]) < 8.0
                and self.good < 4
                and pressured(v, self.current.count)
                and steady_hold(v, i)
            )
            rolling = self.alternate_heading and abs(wrap(yaw - self.yaw)) > 0.14
            if not rolling and (
                early or self.good >= 4 or self.age > 85 and metric < 9 and abs(p[2] - wanted[2]) < 12
            ):
                if self.release_obstacle(e, self.current.ids, i, self.goal, side) is not None:
                    self.stage(v, "opening sweep obstructed")
                    return act(v.last, True)
                self.change(v, "lower", "settled above support" if early else "above support")
            elif self.age > 155:
                if self.alternate_heading:
                    self.stage(v, "wrist sweep stalled")
                    return act(v.last, True)
                self.stop = "carry stalled"
                return act(v.last, True)
            else:
                return go(v, wanted, self.yaw, off, True, 0.53, precision=True)
        if self.phase == "angled_stage":
            cmd = self.angle_route.act(v)
            if self.angle_route.stop == "lost":
                self.retry(v, "lost during tilted approach")
                return act(v.last, True)
            if self.angle_route.stop:
                self.stop = self.angle_route.stop
            elif self.angle_route.ready:
                self.change(v, "putaside", "safe low face after tilt")
            return cmd
        if self.phase == "stage":
            if self.stage_rise and p[2] < self.stage_height - 8 and self.age < 42:
                return go(
                    v,
                    target(self.stage_start, self.stage_height),
                    self.stage_start_yaw,
                    off,
                    True,
                    0.42,
                    precision=True,
                )
            self.stage_rise = False
            # Put a poor pinch down only when it is actually near the
            # table. Check current stock as well as the original plan.
            near_shelf = norm(p[:2] - self.shelf[:2])
            upper = riding(e, i)
            clearance = min(
                norm(q[:2] - p[:2])
                for b, q in enumerate(e.pos)
                if b != i and b not in upper and q[2] > 0.0
            )
            above_table = p[2] - 14.5 * abs(e.rot[i, 2]).sum()
            if (
                not self.attempted_tilt
                and self.stage_above
                and (
                    e.hand_table
                    or (
                        self.age > 72
                        and near_shelf < 15
                        and above_table > 8.5
                        and stationary_load(v, i)
                    )
                )
                and self.age > 24
                and not upper
                and off[2] < -13.0
                and above_table > 8.5
                and e.grip == i
            ):
                self.attempted_tilt = True
                plan = solution(v, i)
                if plan is not None:
                    self.angle_route = AngledStage(v, i, plan)
                    self.change(
                        v,
                        "angled_stage",
                        "fingertips below cube"
                        if e.hand_table
                        else "retained load stopped above staging site",
                    )
                    return act(v.last, True)
            if self.lost >= 2:
                self.retry(v, "lost while staging")
                return act(v.last, False)
            if (
                self.age > 9
                and near_shelf < 12
                and clearance > 39.0
                and p[2] < 23
                and above_table < (1.7 if upper else 8.5)
                and (not upper or norm(e.vel[i]) < 18.0)
            ):
                self.change(
                    v, "putaside", "stage whole support chain" if upper else "free staging surface"
                )
                return act(v.last, False)
            if (
                self.age > 106
                and not self.stage_replanned
                and (near_shelf > 16 or p[2] > 42 or clearance < 39)
            ):
                alternate = find_stage(v, i, self.geometry.sites, self.stage_height, self.shelf)
                self.stage_replanned = True
                if alternate:
                    self.shelf, self.yaw = alternate
                    self.stage_above = False
                    self.stage_start = p.copy()
                    self.stage_start_yaw = bearing(e.hand)
                    self.stage_rise = True
                    self.change(v, "stage", "alternate wrist and clear patch")
                    return act(v.last, True)
            if self.age > 155:
                if near_shelf <= 17 and above_table < 8.5 and clearance > 42.0:
                    self.change(v, "putaside", "supported alternate stage")
                    return act(v.last, False)
                self.stop = "staging stalled"
                return act(v.last, True)
            goal = self.shelf.copy()
            if not self.stage_above and norm(p[:2] - goal[:2]) < 8:
                self.stage_above = True
            if not self.stage_above:
                goal[2] = self.stage_height
            elif upper:
                goal[2] = 14.8
            return go(v, goal, self.yaw, off, True, 0.19 if upper else 0.32, precision=True)
        if self.phase == "putaside":
            if self.age >= 5:
                self.retry(v, "regrasp from stage")
            return act(v.last, False)
        if self.phase == "level_base":
            op = self.level_base
            action = op.act(v)
            if op.reason:
                self.level_attempts.append(op.record(v))
                self.level_base = None
                if e.grip != i:
                    self.retry(v, "lost grip during leveling")
                elif not op.ready:
                    self.stage(v, "could not level base safely")
                else:
                    self.motion = Motion()
                    self.yaw = op.aim
                    self.leveled = True
                    if self.neighbor >= 0:
                        self.setrel = off.copy()
                        self.change(v, "seat", "level grip ready for side contact")
                    else:
                        self.change(v, "place", "level grip ready for release")
            return action
        if self.phase == "level":
            # An outward lean can leave a gap when the load settles. With
            # lateral clearance still available, level the load gently on
            # its own support. Monitor both that support and the neighbor.
            tip = e.rot[i]
            up = np.argmax(abs(tip[2]))
            projected = -14.5 * np.sign(tip[2, up]) * tip[1, up] * self.sign
            movement = norm(e.pos[self.support] - self.base_at_entry)
            if movement > 0.6 or norm(e.pos[self.neighbor] - self.contact_base) > 0.45:
                self.change(v, "place", "bound lower support drift")
                return act(v.last, True)
            if (self.age > 7 and e.support(i, self.support) and abs(projected) < 0.32) or self.age > 29:
                self.leveled = True
                self.change(v, "place", "level contact")
                self.motion.trim[0] = 0.0
                return act(v.last, True)
            aim = self.level_target.copy()
            aim[2] += 0.42 - min(0.72, 0.034 * self.age)
            return go(v, aim, self.yaw, self.level_off, True, 0.08, precision=True)
        if self.phase == "seat":
            if self.age > 16 and (p[2] > self.goal[2] + 16 or abs(p[0] - self.goal[0]) > 12):
                self.stage(v, "obstructed base")
                return act(v.last, True)
            if self.age >= 29 or e.on[i] and self.age >= 8 and norm(e.vel[i]) < 10:
                self.seated = off.copy()
                self.change(v, "place", "align on table")
                self.motion.trim[0] = 0.0
            else:
                pl = self.anchor.copy()
                pl[1] += self.sign * 4.2
                if self.approach_side is not None:
                    pl[1] = self.approach_side
                pl[2] += self.raise_for_slide if self.raise_for_slide else -0.8
                return go(v, pl, self.yaw, self.setrel, True, 0.13, precision=True)
        if self.phase in ("lower", "place"):
            self.yaw = wrap(self.yaw + np.clip(rotation_error(), -0.008, 0.008))
            goal = self.anchor.copy()
            goal[:2] += self.adjust
            # When the wrist is near its flex stop a tilted cube rolls onto
            # its low face at release. Aim behind the intended settled center.
            z = self.geometry.cells[self.cell][1]
            r = e.rot[i]
            up = int(abs(r[2, :]).argmax())
            skew = -14.5 * np.sign(r[2, up]) * r[:2, up]
            height_extra = 14.5 * (abs(r[2, :]).sum() - 1)
            if self.support_offset is None:
                self.support_offset = np.array([max(0.0, (z - 2) * 1.5), 0.0])
            if z >= 3:
                adjust = skew * np.array(
                    [min(1.08, 0.98 + 0.58 * (d.wood - 1.0)) if z >= 4 else 0.61, 0.73]
                )
                if (
                    z == 3
                    and noise > 1
                    and self.neighbor < 0
                    and skew[0] > 2.25
                    and p[2] - self.goal[2] - height_extra < 7.0
                ):
                    # Low grasps put the pad near the bottom corner. When
                    # the wrist tilts the fourth layer forward, allow bounded
                    # extra roll before releasing it onto the existing tower.
                    steep = np.clip((skew[0] - 3.35) / 0.95, 0.0, 1.0)
                    depth_factor = np.clip((-off[2] - 4.8) / 2.0, 0.0, 1.0)
                    low_grasp = np.clip((-off[2] - 5.6) / 1.35, 0.0, 1.0)
                    initial = np.clip((skew[0] - 2.25) / 1.15, 0.0, 1.0)
                    adjust[0] += max(steep * (0.57 + 0.96 * depth_factor), 1.05 * low_grasp * initial)
                if z == 4 and skew[0] > 7.25:
                    # A steep, loaded edge rolls through more than the
                    # projection of the surface normal. Add a bounded
                    # fraction of a*(1-cos(theta)) as tilt passes 30 deg.
                    cosine = float(np.sqrt(max(0.0, 1.0 - (skew[0] / 14.5) ** 2)))
                    weight = 0.17 * np.clip((skew[0] - 7.25) / 1.60, 0.0, 1.0)
                    adjust[0] += min(0.54, weight * 14.5 * (1.0 - cosine))
                    if (
                        noise < 1.0
                        and p[2] - self.goal[2] - height_extra < 6.0
                        and skew[0] > 7.35
                        and adjust[0] < 9.2
                    ):
                        # An inclined face rolls through the horizontal
                        # projection plus part of the lower edge's arc.
                        # Keep enough room to respect the opening envelope.
                        ramp = min(1.0, (skew[0] - 7.35) / 0.62)
                        arc = 14.5 * (1.0 - cosine)
                        adjust[0] += min(9.2 - adjust[0], 1.45, 0.58 * ramp * arc)
                self.support_offset += np.clip(adjust - self.support_offset, -0.125, 0.125)
                goal[:2] -= self.support_offset
            if z < 3 and noise > 1:
                goal[1] -= 0.75 * np.clip(skew[1], -2, 2)
                goal[0] -= 0.54 * np.clip(skew[0], -1.8, 1.8)
            dz = p[2] - self.goal[2]
            if self.phase == "lower":
                if self.age >= 18 and (abs(skew[1]) > 2.5 or z < 2 and abs(skew[0]) > 3.5):
                    if (
                        z == 0
                        and noise > 1
                        and not self.removing
                        and not self.repair
                        and self.experimental_leveling
                    ):
                        self.level_base = LevelBase.prepare(
                            v,
                            i,
                            self.anchor,
                            self.neighbor,
                            self.sign if self.neighbor >= 0 else 0.0,
                            self.opposite,
                        )
                        if self.level_base is not None:
                            self.change(v, "level_base", "flatten held base on free table")
                            return act(v.last, True)
                    self.stage(v, "unstable tilted grasp")
                    return act(v.last, True)
                lower = goal.copy()
                if self.neighbor >= 0 and self.opposite < 0:
                    lower[1] += self.sign * 4.0
                lower[2] += max(5.0, height_extra + 2.4)
                displacement = 0.0
                if z == 0 and self.neighbor >= 0 and self.opposite < 0:
                    displacement = self.sign * (e.pos[self.neighbor, 1] - self.goal[1]) + 29.0
                    if self.approach_side is None and 1.25 < displacement < 5.8:
                        extra = 3.6 + float(np.clip(-self.sign * skew[1], 0.0, 1.6))
                        self.approach_side = e.pos[self.neighbor, 1] + self.sign * (29.0 + extra)
                    if self.approach_side is not None:
                        lower[1] = self.approach_side
                    upper = next((b for b in range(8) if e.support(b, self.neighbor)), None)
                    if upper is not None and 1.15 < displacement < 5.8:
                        lean = self.sign * (e.pos[upper, 1] - e.pos[self.neighbor, 1])
                        if self.sign * side + lean > -0.35:
                            # Keep the flared jaw knuckle above the riding
                            # cube while establishing lateral contact.
                            self.raise_for_slide = float(np.clip(4.0 - off[2], 3.0, 11.0))
                            lower[2] = self.goal[2] + max(7.0, self.raise_for_slide + 1.5)
                # Advance to precision placement when carrying an intact load
                # through a short clock. Apply the same release guards later.
                ahead = (
                    34 <= self.age <= 76
                    and abs(p[2] - lower[2]) < 3.0
                    and norm(p[:2] - lower[:2]) < (2.65 if z >= 3 else 3.5)
                    and pressured(v, self.current.count)
                    and steady_hold(v, i)
                )
                if (
                    ahead
                    or (
                        abs(p[2] - lower[2]) < 2.0
                        and self.age > 25
                        and norm(p[:2] - lower[:2]) < (1.0 if z >= 3 else 2.5)
                        and norm(e.vel[i]) < 15
                    )
                    or self.age > 76
                ):
                    if ahead:
                        self.safeguards.append(
                            dict(
                                operation="settled over site",
                                control=v.i,
                                body=i,
                                age=self.age,
                                cells=self.current.count,
                                remaining=v.remaining,
                            )
                        )
                    self.early_descent = False
                    if (
                        z == 0
                        and (noise > 1 or len(v.params.wall) >= 4 or 1.25 < displacement < 5.8)
                        and self.neighbor >= 0
                        and self.opposite < 0
                    ):
                        self.setrel = off.copy()
                        self.change(v, "seat", "level before alignment")
                        return act(v.last, True)
                    if (
                        noise > 1
                        and 1 <= z <= 2
                        and self.neighbor >= 0
                        and self.opposite < 0
                        and skew[1] * self.sign > 0.23
                        and abs(skew[0]) < 1.8
                    ):
                        self.level_target = self.anchor.copy()
                        # Align to the measured peer before first contact.
                        # Avoid sliding a loaded support several mm.
                        if self.experimental_row_lift:
                            self.level_target[1] += self.sign * max(3.25, 0.85 + abs(skew[1]))
                        else:
                            self.level_target[1] = e.pos[self.neighbor, 1] + self.sign * (
                                29.38 + 0.60 * abs(skew[1])
                            )
                        self.level_off = off.copy()
                        self.base_at_entry = e.pos[self.support].copy()
                        self.contact_base = e.pos[self.neighbor].copy()
                        self.change(v, "level", "level outward tilt on support")
                        return act(v.last, True)
                    self.change(v, "place", "controlled descent")
                    self.motion.trim[0] = 0.0
                else:
                    return go(v, lower, self.yaw, off, True, 0.19, precision=True)
            delta = p[:2] - goal[:2]
            ok = abs(delta[0]) < 0.6 and abs(delta[1]) < (0.36 if self.neighbor >= 0 else 0.5)
            landed = e.support(i, self.support)
            if self.seated is not None:
                # A prior contact can now be lost, including after slip or
                # a neighbor is pushed under the load. Never time out into
                # an unsupported opening.
                if dz - height_extra > 4.0 + self.raise_for_slide or norm(p[:2] - self.goal[:2]) > 9:
                    self.stage(v, "lost seat")
                    return act(v.last, True)
                if self.age <= 1 and self.slide is None and not self.slide_rest:
                    self.slide = HeldSlide.plan(v, i, self.neighbor, self.goal, self.sign)
                    if self.slide is None and not self.raise_for_slide:
                        self.slide = RowContact.prepare(
                            v, self.geometry, self.cell, i, self.neighbor, self.sign
                        )
                    if self.slide is not None:
                        self.slide.elevation = self.raise_for_slide
                    elif self.raise_for_slide:
                        self.slide_rest = True
                        self.restpt = p[:2].copy()
                if self.slide is not None:
                    op = self.slide
                    intent, ok = op.update(v)
                    if op.reason is None:
                        return go(v, intent, self.yaw, off, True, 0.067, precision=True)
                    self.slides.append(op.record(v))
                    self.slide = None
                    if (
                        self.raise_for_slide
                        and op.reason in ("aligned", "brake", "no more lead", "time")
                        and abs(op.distance - op.travel) < 1.6
                    ):
                        self.slide_rest = True
                        self.restpt = p[:2].copy()
                        self.change(v, "place", "lower after shoulder clearance")
                        return act(v.last, True)
                    if ok:
                        self.change(v, "release", "supported neighbor alignment")
                        self.withdraw_plan(v, self.cell, i)
                        return act(v.last, False)
                    if (
                        op.reason in ("aligned", "brake", "no more lead", "time")
                        and op.count > 0
                        and e.grip == i
                        and e.opposed_ticks >= 8
                        and abs(op.distance - op.travel) < 1.85
                        and abs(dz - height_extra) < 2.6
                        and not op.riders
                        and e.support(op.j, TABLE)
                        and e.clear(op.j)
                        and abs(p[0] - self.goal[0]) < 4.5
                    ):
                        # The base has moved into place while its neighbor
                        # may still be just off the table. Preserve the
                        # verified grasp and lower without chasing the row.
                        self.slide_rest = True
                        self.recent_slide = e.pos[op.j].copy()
                        self.restpt = self.goal[:2].copy()
                        self.restpt[0] += 0.24
                        self.restpt[1] = e.pos[op.j, 1] + self.sign * 29.14
                        self.change(v, "place", "finish placement after side contact")
                        return act(v.last, True)
                    self.stage(v, "release side pressure safely")
                    return act(v.last, True)
                if self.slide_rest:
                    # Reseat before release. No action is commanded to the
                    # upper cube, even if its lean starts to change.
                    goal[:2] = self.restpt
                    goal[2] = self.goal[2] - 0.32
                    if self.recent_slide is not None:
                        peer = e.pos[self.neighbor]
                        disturbed = norm(peer - self.recent_slide) > 0.92 or not e.support(
                            self.neighbor, TABLE
                        )
                        if disturbed or v.recent_hits & ~(1 << i):
                            self.stage(v, "bound motion after slide")
                            return act(v.last, True)
                        seated_gap = self.sign * (p[1] - peer[1]) - 29.0
                        if self.age > 18 and seated_gap > 0.5:
                            goal[1] -= self.sign * min(0.52, (self.age - 18) * 0.027)
                        # A tilted bottom corner can already touch the side
                        # face while center spacing still exceeds one pitch.
                        # Require real table support and check both the actual
                        # separation and the estimated post-release center.
                        projected = seated_gap + 0.80 * self.sign * skew[1]
                        rolling_contact = (
                            landed
                            and self.age >= 10
                            and 0.52 < seated_gap < 1.7
                            and abs(projected) < 0.38
                            and abs(face_gap(e.pos, e.rot, i, self.neighbor)) < 0.30
                            and abs(p[0] - peer[0] + 0.6 * skew[0]) < 2.7
                            and not v.recent_hits & ~(1 << i)
                            and e.opposed_ticks >= 8
                            and (
                                np.linalg.norm(e.vel[i]) < 8
                                or (
                                    e.hand_table
                                    and e.opposed_ticks >= 48
                                    and v.recent_support[i] & (1 << TABLE)
                                    and v.recent_support[self.neighbor] & (1 << TABLE)
                                    and np.linalg.norm(e.vel[i]) < 26.0
                                    and len(v.history) >= 7
                                    and max(norm(p - h[5][i]) for h in v.history[-7:]) < 0.075
                                    and max(norm(peer - h[5][self.neighbor]) for h in v.history[-7:])
                                    < 0.12
                                )
                            )
                        )
                        if (abs(seated_gap) > 0.52 and not rolling_contact) or abs(
                            p[0] - self.goal[0]
                        ) > 1.78:
                            landed = False
                    if self.age > 80:
                        self.stage(v, "clearance landing blocked")
                        return act(v.last, True)
                    if landed and self.age > 6 and norm(p[:2] - self.goal[:2]) < 3.4:
                        self.change(v, "release", "aligned and supported")
                        self.withdraw_plan(v, self.cell, i)
                        return act(v.last, False)
                    return go(v, goal, self.yaw, off, True, 0.072, precision=True)
                gap = (p[1] - e.pos[self.neighbor, 1]) * self.sign - 29.0
                goal = self.anchor.copy()
                goal[0] += self.adjust[0]
                goal[1] += self.sign * (0.28 - max(0, min(0.64, (self.age - 23) * 0.025)))
                goal[2] += 0.25
                if (
                    abs(gap) < 0.30
                    and abs(p[0] - goal[0]) < 1.45
                    and self.age > 6
                    or self.age > 78
                    and norm(delta) < 2.8
                ):
                    self.change(v, "release", "release aligned side")
                    self.withdraw_plan(v, self.cell, i)
                    return act(v.last, False)
                if self.age > 85:
                    if not landed or norm(delta) > 4:
                        self.stage(v, "unsettled side")
                        return act(v.last, True)
                    self.change(v, "release", "check row after landing")
                    self.withdraw_plan(v, self.cell, i)
                    return act(v.last, False)
                return go(v, goal, self.yaw, off, True, 0.086, precision=True)
            if noise > 1 and self.neighbor >= 0 and self.opposite < 0 and z <= 2:
                # Approach the side face slowly before releasing the cube.
                # Regulate relative to the measured original neighbor position.
                gap = (p[1] - e.pos[self.neighbor, 1]) * self.sign - 29.0
                if z >= 1:
                    if self.contact_base is None:
                        self.contact_base = e.pos[self.neighbor].copy()
                    moved = (self.contact_base[1] - e.pos[self.neighbor, 1]) * self.sign
                    side_force = v.side_loads.get(tuple(sorted((i, self.neighbor))), 0.0)
                    drift_limit = 0.22 + 0.11 * float(d.wood)
                    predicted_gap = gap + 0.66 * float(self.sign * skew[1])
                    if (
                        self.experimental_row_lift
                        and self.leveled
                        and not self.row_lift_tried
                        and self.age < 3
                        and predicted_gap > 1.05
                    ):
                        self.row_lift = RowLift.prepare(
                            v, i, self.neighbor, self.support, self.goal, self.sign
                        )
                        self.row_lift_tried = self.row_lift is not None
                    if self.row_lift is not None:
                        op = self.row_lift
                        command = op.step(v)
                        if command is not None:
                            return command
                        self.row_lift = None
                        self.safeguards.append(op.info(v))
                        self.motion = Motion()
                        if op.reason in ("row reached", "side load", "brake") or abs(gap) < 0.8:
                            self.change(v, "place", "land after lateral approach")
                        else:
                            self.stage(v, "pause side delivery with poor clearance")
                        return act(v.last, True)
                    # A supporting face alone is insufficient when the new
                    # cube is still outside the row. Keep the real grasp,
                    # unweight the base and approach the neighbor in plane.
                    if (
                        self.age >= 6
                        and landed
                        and self.gap_start is None
                        and gap > 1.1
                        and predicted_gap > 1.05
                        and side_force < 0.01
                    ):
                        self.gap_start = (
                            self.age,
                            p.copy(),
                            e.pos[self.support].copy(),
                            e.pos[self.neighbor].copy(),
                        )
                        self.spacing_repairs.append(
                            dict(
                                t=v.i,
                                cell=self.cell,
                                body=i,
                                gap=gap,
                                predicted=predicted_gap,
                                support=self.support,
                                neighbor=self.neighbor,
                            )
                        )
                    if self.gap_start is not None:
                        began, at, base0, peer0 = self.gap_start
                        elapsed = self.age - began
                        drift = max(
                            norm(e.pos[self.support] - base0), norm(e.pos[self.neighbor] - peer0)
                        )
                        if (
                            elapsed < 38
                            and gap > 0.56
                            and predicted_gap > 0.53
                            and side_force < 0.01
                            and drift < 0.45
                        ):
                            floating = goal.copy()
                            floating[2] = self.goal[2] + height_extra + 1.72
                            if dz - height_extra < 0.84 and elapsed < d.delay + 6:
                                floating[:2] = at[:2]
                            else:
                                spacing = 29.14 - np.clip(0.63 * self.sign * skew[1], -1.6, 0.35)
                                floating[1] = peer0[1] + self.sign * spacing
                            return go(v, floating, self.yaw, off, True, 0.09, precision=True)
                    stop = moved > drift_limit or side_force > 0.01 and predicted_gap < 0.4
                    if (
                        stop
                        and abs(delta[0]) < 1.55
                        and -0.3 < dz - height_extra < 2.35
                        and self.age >= 6
                    ):
                        soft = SoftLanding.ease(v, self.geometry, self.cell, i, self.sign)
                        if soft is not None:
                            first = soft.advance(v)
                            if first is not None:
                                self.soft = soft
                                self.change(v, "soft_land", "unweight before opening along row")
                                return first
                        self.change(v, "release", "relieve side contact")
                        self.withdraw_plan(v, self.cell, i)
                        return act(v.last, False)
                    if moved > 0.16 or side_force > 0.03:
                        # Never follow the load sideways as the neighbor
                        # slips. Hold tangential position against the
                        # original frame while the last vertical motion lands.
                        target_y = self.contact_base[1] + self.sign * (29.0 + abs(skew[1]) * 0.52)
                        goal[1] += self.sign * max(0.0, min(1.35, (target_y - goal[1]) * self.sign))
                else:
                    moved = 0.0
                    side_force = 0.0
                bad = gap > 0.36 and dz < height_extra + 4 and self.age > 15
                if bad and moved < 0.16 and side_force < 0.03:
                    goal[1] -= self.sign * min(1.35, 0.045 * (self.age - 15))
                    ok = False
                if abs(gap) < 0.34 and norm(delta) < 1.2 and self.age > 13:
                    ok = True
                if gap < 0.24 and self.age >= 10 and abs(dz - height_extra) < 3 and abs(delta[0]) < 1.6:
                    landed = True
            # The surface can be supported even with its center too far
            # outside the safe opening envelope. Hold the jaws until both
            # tests agree, using the real center after any slip.
            distance = norm(p[:2] - self.goal[:2])
            if distance > 10.85 or (self.age > 45 and dz - height_extra > 4.85):
                if self.age > 102:
                    self.stage(v, "outside release envelope")
                    return act(v.last, True)
                correction = goal[:2] - self.goal[:2]
                goal[:2] = self.goal[:2] + correction * min(1.0, 9.0 / max(1.0, norm(correction)))
                goal[2] += height_extra + (0.4 if landed else 1.4)
                return go(v, goal, self.yaw, off, True, 0.12, precision=True)
            good = (
                ok and -0.05 < dz - height_extra < 2.4 and norm(e.vel[i]) < 8 and np.max(abs(v.dq)) < 3
            )
            self.good = self.good + 1 if good else 0
            if (
                self.good >= 2
                or (landed and self.age > 6 and norm(delta) < 3)
                or self.age >= 65
                and norm(delta) < 3.5
                and abs(dz - height_extra) < 4
            ):
                if z >= 3 and self.neighbor < 0:
                    soft = SoftLanding.prepare(v, self.geometry, self.cell, i)
                    if soft is not None:
                        first = soft.advance(v)
                        if first is not None:
                            self.soft = soft
                            self.change(
                                v,
                                "soft_land",
                                "pause before tilted opening"
                                if soft.dz == 0
                                else "lower the final exposed cube",
                            )
                            return first
                self.change(v, "release", "land")
                self.withdraw_plan(v, self.cell, i)
                return act(v.last, False)
            if self.age > 105:
                if landed and norm(delta) < 8:
                    self.change(v, "release", "unload supported contact")
                    self.withdraw_plan(v, self.cell, i)
                    return act(v.last, False)
                self.stage(v, "blocked descent")
                return act(v.last, True)
            if (
                self.neighbor < 0
                and not self.leveled
                and not self.early_descent
                and 24 <= self.age < 55
                and abs(dz - height_extra) < 3.0
                and norm(delta) < 2.5
                and pressured(v, self.current.count)
                and steady_hold(v, i)
            ):
                self.early_descent = True
                self.safeguards.append(
                    dict(
                        operation="settled at placement",
                        control=v.i,
                        body=i,
                        age=self.age,
                        cells=self.current.count,
                        remaining=v.remaining,
                    )
                )
            goal[2] += (max(0.0, height_extra - 0.25) if z >= 3 or noise > 1 else 0.0) + (
                0.46 if self.leveled else 1.55 if self.age < 55 and not self.early_descent else 0.5
            )
            return go(v, goal, self.yaw, off, True, 0.12, precision=True)
        if self.phase == "soft_land":
            command = self.soft.advance(v)
            if command is not None:
                return command
            self.settling_attempts.append(self.soft.record(v))
            if e.grip != i:
                self.retry(v, "lost during final placement")
                return act(v.last, True)
            if not self.soft.safe_open(v):
                self.stage(v, "recheck after final contact")
                return act(v.last, True)
            self.motion = Motion()
            self.change(v, "release", "open after final contact check")
            self.withdraw_plan(v, self.cell, i)
            return act(v.last, False)
        if self.phase == "repinch":
            # Stationary closure only. Do not steer the cube with an empty
            # finger. Re-plan after two pads retain the real load.
            if self.held >= 4 and e.opposed_ticks >= 8 and slip < 1.1:
                self.current = self.geometry.inspect(e, exclude=i)
                if self.geometry.cells[self.cell][1] >= 3:
                    # Preserve the face already between the pads. A quarter
                    # turn near the wall can sweep the camera through it.
                    self.yaw = wrap(yaw - turn(face_angle(e.rot[i])))
                else:
                    self.yaw = turn(yaw - turn(face_angle(e.rot[i])))
                self.pick_to_repair = False
                self.repair = True
                self.removing = False
                self.crossing = 0.0
                self.gap_start = None
                self.approach_side = None
                self.contact_base = self.seated = self.slide = self.support_offset = None
                self.raise_for_slide = 0.0
                self.slide_rest = self.leveled = False
                self.recent_slide = None
                self.motion = Motion()
                self.adjust = np.zeros(2)
                self.change(v, "lower", "reposition captured cell")
                return act(v.last, True)
            if self.age > 15 and e.grip < 0:
                self.change(v, "withdraw", "local grip missed")
                return act(v.last, False)
            if self.age > 24:
                self.change(v, "secure", "local load still settling")
            return act(v.last, True)
        if self.phase == "release":
            if self.age > 3 and e.grip != i and v.jaw > 28:
                key = (self.cell, i)
                if self.age < 13 and self.local_tries.get(key, 0) < 2:
                    option = local_error(v, self.geometry, self.cell, i)
                    if option is not None and noise < 9:
                        # When the entire error is a seam shared by multiple
                        # bodies, a single regrasp need not fix the base.
                        state = option[-1]
                        if end_candidate(v, self.geometry, state, self.column_attempts) is not None:
                            option = None
                    if option is not None:
                        carrier, other, sign, anchor, status = option
                        if not e.settled(status.ids, v.tol.settle):
                            return act(v.last, False)
                        self.audit.append((v.i, i, self.cell, self.geometry.inspect(e)))
                        self.local_tries[key] = self.local_tries.get(key, 0) + 1
                        self.support, self.neighbor, self.sign, self.anchor = (
                            carrier,
                            other,
                            sign,
                            anchor,
                        )
                        self.opposite = -1
                        self.held = self.lost = 0
                        self.origin = p.copy()
                        self.change(v, "repinch", "correct after quiet release")
                        return act(v.last, True)
                self.change(v, "withdraw", "pads open")
            elif self.age > 27:
                if self.age < 40:
                    return act(v.last + np.array([0.0, -0.28, -0.15, 0.35, 0.0]), False)
                if self.reseats < 2 and e.grip == i:
                    self.reseats += 1
                    self.change(v, "secure", "clear stuck release")
                    return act(v.last, True)
                self.stop = "stuck"
                return act(v.last, False)
            else:
                return act(v.last, False)
        if self.phase == "withdraw":
            if (e.close_by[i] > 46 and self.age >= 7 or self.age > 29) and e.clear(i):
                self.change(v, "inspect", "arm clear")
            elif self.age > 62:
                self.stop = "withdraw stall"
                return act(v.last, False)
            elif self.age < 10 and self.goal[2] >= 70 and norm(hand[:2] - self.relief[:2]) > 2.0:
                return go(v, self.relief, self.yaw, (0, 0, 0), False, 0.32)
            else:
                return go(
                    v,
                    self.withdraw,
                    self.yaw,
                    (0, 0, 0),
                    False,
                    0.98 if noise > 1 else 0.43,
                    precision=True,
                )
        if self.phase == "inspect":
            if self.age >= 5 and e.settled([i], v.tol.settle) or self.age > 37:
                status = self.geometry.inspect(e)
                self.audit.append((v.i, self.i, self.cell, status))
                if not status.valid[self.cell]:
                    self.update_landing(v, status)
                    self.attempts[self.cell, i] = 1 + self.attempts.get((self.cell, i), 0)
                self.choose(v)
            if noise > 1:
                move = v.last.copy()
                if self.age <= 7:
                    move[1] -= 2.3
                return act(move, False)
            return act(v.last, False)
        raise ValueError(self.phase)

    def update_landing(self, v, status):
        """Carry a bounded residual into a regrasp of the same body.

        Never adjust the scoring grid or reuse an error on a different
        support. A cold takeover can proceed without any of this memory.
        """
        i, k = self.i, self.cell
        issue = set(status.issues[k])
        if status.ids[k] != i or not issue.intersection(("layer", "grid")):
            return
        low = self.geometry.below[k]
        support = TABLE if low < 0 else status.ids[low]
        if support < 0 or not v.e.support(i, support) or not v.e.quiet[i]:
            return
        goal = self.geometry.sites[k]
        preferred = goal[:2].copy()
        if support != TABLE:
            preferred += 0.62 * (v.e.pos[support, :2] - preferred)
        delta = preferred - v.e.pos[i, :2]
        if norm(delta) > 6.0:
            return
        key = k, i, support
        old = self.landing_corrections.get(key, np.zeros(2))
        correction = np.clip(0.67 * old + 0.73 * delta, -2.4, 2.4)
        if any(
            b >= 0
            and abs(self.geometry.sites[a, 1] - goal[1]) < 29.1
            and a != k
            and abs(self.geometry.sites[a, 2] - goal[2]) < 0.1
            for a, b in enumerate(status.ids)
        ):
            correction[1] = 0.0
        self.landing_corrections[key] = correction
        self.placement_updates.append(
            dict(
                t=v.i,
                cell=k,
                body=i,
                support=support,
                residual=delta.tolist(),
                next_correction=correction.tolist(),
            )
        )

    def stage(self, v, why):
        p = v.e.pos[self.i]
        e = v.e
        # Prefer the vacated supply position. Keep alternatives away from the wall.
        upper = riding(e, self.i)
        candidates = [self.origin.copy()]
        for x in (173, 211, 135, 252):
            for y in (130, -130, 178, -178, 95, -95):
                candidates.append(np.array([x, y, 16.5]))

        def cost(q):
            r = norm(q[:2] - v.params.dynamics.base[:2])
            near = min(
                norm(q[:2] - o[:2]) for j, o in enumerate(e.pos) if j != self.i and j not in upper
            )
            gap = min(norm(q[:2] - o[:2]) for o in self.geometry.sites)
            if not 145 < r < 254 or near < 48 or gap < (93.0 if max(e.pos[:8, 2]) > 77 else 56.0):
                return 10000.0
            if max(v.params.dynamics.sigma) > 1:
                for cell in self.geometry.sites:
                    delta = q[:2] - cell[:2]
                    if -54.0 < delta[0] < 88.0 and abs(delta[1]) < 36.0:
                        return 10000.0
            penalty = 0.0
            if max(v.params.dynamics.sigma) > 1.0:
                ref = min(norm(q[:2] - b[:2]) for b in e.pos[8:])
                penalty = 3.5 * max(0.0, 115.0 - ref)
            return norm(q[:2] - p[:2]) - 0.24 * near + penalty

        self.shelf = min(candidates, key=cost).copy()
        self.shelf[2] = 16.5
        self.stage_start_yaw = bearing(e.hand)
        self.yaw = self.stage_start_yaw
        self.stage_replanned = False
        self.attempted_tilt = False
        obstruction = max(
            [q[2] + 36 for j, q in enumerate(e.pos[:8]) if j != self.i and j not in upper] + [68]
        )
        self.stage_height = max(68.0, min(159.0, max(p[2] + 16.0, obstruction)))
        nominal = cost(self.shelf) < 10000.0
        if not nominal or usable_wrist(v, self.i, self.shelf, self.yaw, self.stage_height) < -0.4:
            choice = find_stage(v, self.i, self.geometry.sites, self.stage_height)
            if choice is not None:
                self.shelf, self.yaw = choice
            elif not nominal:
                self.stop = "no free stage"
                return
        self.stage_above = False
        self.stage_start = p.copy()
        self.stage_rise = norm(p[:2] - self.shelf[:2]) > 45
        self.change(v, "stage", why)
