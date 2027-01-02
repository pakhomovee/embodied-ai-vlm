"""Fine ungrasped corrections with the physical fixed finger, at the ordinary 30 Hz."""

from dataclasses import dataclass
from math import atan2, pi

import numpy as np

from geometry import fk, wrap
from motion import Motion, norm, solve, target
from residual import pad_uncertainty
from scoring import TABLE, pose_angles


@dataclass(frozen=True)
class Push:
    body: int
    along: tuple
    distance: float
    kind: str = "face"
    label: str = "offset"


class Nudge:
    def __init__(self, v, push):
        self.push = push
        self.i = i = push.body
        self.u = np.array(push.along, dtype=float)
        self.u /= norm(self.u)
        self.m = Motion()
        self.original = v.e.pos.copy()
        self.p = self.original[i]
        self.near = [
            b
            for b in range(8)
            if b != i
            and norm(self.original[b, :2] - self.p[:2]) < 26
            and self.original[b, 2] > self.p[2]
        ]
        self.distance = push.distance
        self.ceiling = min(181.0, max(68.0, float(np.max(self.original[:8, 2])) + 46))
        self.state = "above"
        self.age = 0
        self.start = v.i
        self.stopped = None
        self.done = False
        self.peak = 0.0
        self.initial_contact = None
        self.taps = []
        self.force = 0.0
        self.travel = 0.0
        self.best = 0.0
        self.quiet = 0
        self.yaw = atan2(self.u[1], self.u[0])
        self.outer = push.kind == "back"
        if self.outer:
            self.yaw = wrap(self.yaw + pi)
        self.face = self.p.copy()
        self.high = self.p[2] > 65.0
        self.tip = (0, 0, 0)
        # Positive X of the tool points through the fixed finger, and its
        # calibrated inner planar land is at x = 0 in the grasp frame.
        self.face[:2] -= self.u * (14.5 + (9.35 if self.outer else 0.0))
        self.face[2] += 8.0 if self.outer else -0.5
        if self.high:
            self.face = self.p.copy()
            self.face[:2] -= self.u * 14.5
            self.face[2] += 13.7 if self.outer else 1.0
            self.tip = (18.85, 0.4, -32.0) if self.outer else (0.08, 0.4, 5.68)
            if self.outer and self.u[0] < -0.9:
                # The rear of the fixed finger has a short, flat root.
                # Keep the wrist mount above the top surface and bring
                # that flat contact face toward the cube.
                self.tip = (27.26, 0.4, -55.18)
                self.face[2] = self.p[2] + 12.0
        # When straddling a second cube the opposite pad needs its own
        # clearance on the far side, including on the way back out.
        along = (self.original[:8, :2] - self.p[:2]) @ self.u
        lateral = abs((self.original[:8, :2] - self.p[:2]) @ self.u[::-1])
        self.straddle = (
            not self.outer
            and abs(self.u[1]) > 0.9
            and np.any((along > 20) & (along < 40) & (lateral < 19))
        )
        self.lead = -8.0
        self.first = self.face.copy()
        self.first[:2] -= self.u * (
            2.4 if self.straddle else 6.5 if self.near else 15.0 if self.high else 10.0
        )
        self.history = []
        self.probes = 0
        self.last_advance = 0.0
        d = v.params.dynamics
        q, _, _ = solve(d.base, self.face, self.yaw, self.tip, min(93.0, v.upper[3] + d.bias[3] - 1.0))
        self.spread = pad_uncertainty(d, q, np.array(self.tip), self.u)
        # Reserve alignment space in all directions, including vertical
        # motion that could contact a rider before the selected base.
        self.limits = np.array([min(0.50, max(0.25, self.distance * 0.35)), 0.65, 1.0])
        self.clearance = self.reference_margin(v)
        self.inset = None
        if self.high and self.outer and self.u[0] < -0.9 and self.clearance < 3.0:
            # Search shorter entries while preserving the same margin.
            # Shorten the return stroke too, so it fits the sampled route.
            for offset in (10.0, 7.0, 5.0):
                self.first = self.face.copy()
                self.first[:2] -= offset * self.u
                self.clearance = self.reference_margin(v)
                if self.clearance >= 3.0:
                    self.inset = offset
                    break
        self.lower_pad = False
        if (
            self.high
            and self.outer
            and self.u[0] < -0.9
            and self.clearance < 3.0
            and max(d.sigma) < 1
            and not self.near
        ):
            # The shorter rear pad shifts the wrist away from the model.
            # Recompute the error envelope using that actual contact point.
            old = self.tip, self.face.copy(), self.first.copy(), self.clearance, self.spread
            self.tip = (18.85, 0.4, -32.0)
            self.face[2] = self.p[2] + 13.7
            q, _, _ = solve(
                d.base, self.face, self.yaw, self.tip, min(93.0, v.upper[3] + d.bias[3] - 1.0)
            )
            self.spread = pad_uncertainty(d, q, np.array(self.tip), self.u)
            for offset in (10.0, 7.0, 5.0):
                self.first = self.face.copy()
                self.first[:2] -= offset * self.u
                self.clearance = self.reference_margin(v)
                if self.clearance >= 3.0 and np.all(self.spread <= self.limits):
                    self.inset = offset
                    self.lower_pad = True
                    break
            if not self.lower_pad:
                self.tip, self.face, self.first, self.clearance, self.spread = old
        self.safe = bool(np.all(self.spread <= self.limits)) and self.clearance >= 3.0
        self.contact_mu = d.wood if self.p[2] > 30 else 0.5 * (d.wood + d.table)
        self.speed = (
            (0.06 if self.high and self.outer else 0.075 if self.high else 0.10)
            * np.clip(self.contact_mu, 0.75, 1.12)
            / np.sqrt(max(1.0, len(self.near) + 1))
        )
        self.threshold = 1.30 * max(0.75, self.contact_mu) * (1 + 0.3 * len(self.near))
        # Actual hull mass and effective contact friction. The static force
        # is the quasi-static estimate, distinct from a transient peak.
        self.mass_g = float(sum(v.mass[[i] + self.near]))
        self.static_N = 0.45 * self.contact_mu * self.mass_g * 0.00981
        self.mu_dynamic = 0.36 * self.contact_mu
        self.lag = d.delay + (d.servo_ticks + 12) / 8.0
        self.speed *= float(np.clip(np.sqrt(np.mean(d.damping[:4]) / np.mean(d.k[:4])), 0.90, 1.07))
        self.support = next((b for b in range(8) if v.e.support(i, b)), None)
        self.rider_drift = 0.0
        self.support_drift = 0.0
        self.brake_prediction = 0.0
        self.at_brake = 0.0
        self.peak_speed = 0.0
        self.peak_step = 0.0
        self.contact_controls = 0
        self.reaction = 0.0
        self.descend_z = None
        self.other_hits = 0
        self.last_clearance = None
        self.clearance_at_exit = None

    def reference_margin(self, v):
        """Screen the closing knuckle and wrist as well as the tip.

        The outer route has a low closed jaw on the reference side of
        the payload. Compute conservative tool-frame bounds through
        approach and relief, including all occupied reference levels.
        """
        if not self.outer:
            return 100.0
        d = v.params.dynamics
        wrist = min(93.0, v.upper[3] + d.bias[3] - 1.0)
        h = max(self.ceiling, max(self.original[[self.i] + self.near, 2]) + 52)
        z = np.linspace(h, self.first[2], 7)
        points = [target(self.first, k) for k in z] + [self.face]
        ref = v.e.pos[8:]
        rot = v.e.rot[8:]
        boxes = list(v.shell) + [
            (np.array([-43.0, -11.0, -49.0]), np.array([-15.0, 11.0, 9.0])),
            (np.array([-43.0, -24.0, -86.0]), np.array([-11.0, 25.0, -46.0])),
        ]
        distance = 100.0
        for p in points:
            q, _, _ = solve(d.base, p, self.yaw, self.tip, wrist)
            m = fk(d.base, q)
            u = (ref - m[:3, 3]) @ m[:3, :3]
            half = 14.5 * abs(m[:3, :3].T @ rot).sum(2)
            for lo, hi in boxes:
                distance = min(distance, float(np.max(np.maximum(lo - u, u - hi) - half, axis=1).min()))
        return distance

    def change(self, name):
        self.state = name
        self.age = 0
        self.quiet = 0

    def end(self, reason, v):
        if self.state in ("brake", "leave", "verify"):
            return
        self.stopped = reason
        self.at_brake = self.travel
        self.unload_issues = v.last.copy()
        self.brake_prediction = self.reaction
        self.out = v.e.hand[:3, 3] + v.e.hand[:3, :3] @ self.tip
        self.out[:2] -= self.u * (3.8 if self.straddle else 9.0)
        if self.inset is not None:
            self.out[0] = min(self.out[0], self.first[0] - 0.3)
        self.change("brake")

    def act(self, v):
        self.age += 1
        e = v.e
        i = self.i
        p = e.pos[i]
        hand = e.hand[:3, 3] + e.hand[:3, :3] @ self.tip
        actual = (hand[:2] - self.face[:2]) @ self.u
        dx = p - self.p
        travel = dx[:2] @ self.u
        self.travel = travel
        self.best = max(self.best, travel)
        speed = e.vel[i, :2] @ self.u
        force = max(v.pad_peak[i]) * 240
        self.peak = max(self.peak, force)
        self.force = force
        if force > 0:
            self.contact_controls += 1
            if self.initial_contact is None:
                self.initial_contact = v.i
        for k in self.near:
            self.rider_drift = max(self.rider_drift, norm(e.pos[k] - self.original[k] - dx))
        if self.support is not None:
            self.support_drift = max(
                self.support_drift, norm(e.pos[self.support] - self.original[self.support])
            )
        # A high instantaneous contact speed alone is a poor braking
        # predictor. Bound free sliding with v^2/(2 mu g), and include
        # lead still in the actuator pipeline only while the pad advances.
        positive = max(0.0, speed)
        self.peak_speed = max(self.peak_speed, positive)
        inertia = positive**2 / (2.0 * 9810.0 * self.mu_dynamic)
        lead = min(self.speed * self.lag, max(0.0, self.lead - actual))
        # Release studies show arm compliance adds motion even when the
        # nominal lead has caught up. Differentiate radial fixed-pad and
        # transverse back-of-pad motion. Loaded columns stop more abruptly.
        gain = 0.57 if self.outer else (1.12 if self.near else 1.18)
        drive = self.speed * self.lag * gain
        rolling = min(0.48, inertia)
        self.reaction = rolling + max(0.52 * lead, drive)
        if self.near and not self.straddle and not self.outer:
            # A radial push stores more forearm deflection than a
            # transverse one. Estimate residual travel over the known lag.
            unload = 0.50 * self.speed * self.lag * np.sqrt(0.45 / self.contact_mu)
            self.reaction += min(0.85, unload, 0.38 * self.distance)
        elif self.high and self.outer and self.u[0] < -0.9 and self.support is not None:
            # Allow an already stable upper interface to settle closer
            # to its center before committing the final fraction of a mm.
            self.reaction += min(0.66, max(0.0, self.distance - 1.0) * 0.40)
        side = abs(np.cross(np.r_[self.u, 0], dx)[2])
        peak_tilt = max(pose_angles(e.rot[[i] + self.near])[0])
        self.history.append((v.i, self.state, actual, travel, speed, force, peak_tilt))
        close = self.outer
        self.other_hits |= v.recent_hits & ~(1 << i)
        if self.state not in ("brake", "leave", "verify"):
            if (
                e.grip != -1
                or e.hand_table
                or e.touched & ~(1 << i)
                or self.other_hits
                or v.recent_table
                or v.recent_opposition
            ):
                self.end("wrong contact", v)
            elif self.rider_drift > 1.2 or self.support_drift > 0.80:
                self.end("support drift", v)
            elif peak_tilt > 3.5 or side > 1.6 or abs(dx[2]) > 1.2:
                self.end("tilt or cross motion", v)
            elif force > self.threshold:
                self.end("load bound", v)
            elif self.best - travel > 0.65:
                self.end("slip", v)
            elif travel > 0.1 and (
                travel + self.reaction >= self.distance - 0.03 or travel >= self.distance - 0.08
            ):
                self.end("reached", v)
            elif v.i - self.start > 330:
                self.end("time", v)
        if self.state == "above":
            top = target(self.first, max(self.ceiling, max(self.original[[i] + self.near, 2]) + 49))
            self.quiet = self.quiet + 1 if norm(hand - top) < 6.0 else 0
            if self.quiet >= 3:
                self.change("lower")
            elif self.age > 105:
                self.end("approach", v)
            else:
                return self.m.go(v, top, self.yaw, self.tip, close, 0.58, precision=True)
        if self.state == "lower":
            self.quiet = self.quiet + 1 if norm(hand - self.first) < 2.5 and max(abs(v.dq)) < 5 else 0
            if self.quiet >= 4 or self.age >= 70 and norm(hand - self.first) < 4.5:
                self.lead = min(-1.5 if self.straddle else -4.0, max(-18.0, actual))
                self.change("advance")
            elif self.age > 132:
                self.end("descent", v)
            else:
                goal = self.first
                if self.near and not self.straddle or self.inset is not None:
                    # At a short reach, a long interpolation between joint
                    # configurations bows the fingertip into the upper block.
                    # Follow a vertical line in the world frame instead.
                    if self.descend_z is None:
                        self.descend_z = hand[2]
                    self.descend_z = max(self.first[2], self.descend_z - 1.2, hand[2] - 9.0)
                    goal = target(self.first, self.descend_z)
                return self.m.go(
                    v,
                    goal,
                    self.yaw,
                    self.tip,
                    close,
                    0.13 if self.high or self.near and not self.straddle else 0.25,
                    precision=True,
                )
        if self.state == "advance":
            if self.age == 0:
                self.taps.append((v.i, travel))
            if self.age > 200:
                self.end("probe limit", v)
            else:
                # The planned contact stroke is incremented in submillimetre
                # steps. Feedback can stop it early, including during delay.
                left = self.distance - travel
                step = min(0.34 if actual < -3.0 else self.speed, 0.5, max(0.0, left * 0.25))
                # Near the upper wrist limit, the tilted back face can
                # meet the block before the nominal landmark reaches it.
                # Drain the fast approach from the known queue first.
                if self.high and self.outer and self.u[0] < -0.9:
                    remaining = min(-actual, -self.lead)
                    if remaining < 5.2 or force > 0:
                        step = min(step, self.speed)
                    elif remaining < 8.5:
                        step = min(step, 0.13)
                if force > 3.5 * self.static_N and travel > 0.1:
                    step *= 0.50
                self.peak_step = max(self.peak_step, step)
                self.lead = min(self.distance + (0.25 if not self.outer else 0.15), self.lead + step)
                waypoint = self.face.copy()
                waypoint[:2] += self.u * self.lead
                return self.m.go(v, waypoint, self.yaw, self.tip, close, 0.075, precision=True)
        if self.near and self.state in ("brake", "leave"):
            # Minimum distance from the fixed pad plane to any member of
            # the translated stack, including a possible overhanging rider.
            self.last_clearance = min(
                float((e.pos[j, :2] - hand[:2]) @ self.u - 14.5 * np.abs(self.u @ e.rot[j, :2]).sum())
                for j in [i] + self.near
            )
        if self.state == "brake" and self.near:
            if self.u[0] > 0.9 and not self.outer and self.age <= v.params.dynamics.delay + 5:
                # The elbow can stick while the shoulder leads the commanded
                # retreat. Flex the wrist first, which relieves pressure
                # without asking the shoulder to move farther into the wall.
                release = self.unload_issues.copy()
                release[3] += min(1.82, 0.61 * (1 + self.age))
                return v.action(release, close)
            clear = self.last_clearance >= 1.45 and not v.recent_hits and max(abs(v.dq)) < 10
            self.quiet = self.quiet + 1 if clear else 0
            if self.quiet >= 2 and self.age >= self.lag + 3.0:
                self.clearance_at_exit = self.last_clearance
                self.change("leave")
            elif self.age > 48:
                self.stopped = "retreat clearance"
                self.clearance_at_exit = self.last_clearance
                self.change("leave")
            else:
                if (
                    self.straddle
                    and self.age in (21, 31, 41)
                    and self.last_clearance < 1.45
                    and not self.other_hits
                ):
                    self.out[:2] -= 0.33 * self.u
                return self.m.go(v, self.out, self.yaw, self.tip, close, 0.13, precision=True)
        if self.state == "brake":
            if self.age >= v.params.dynamics.delay + 8:
                self.change("leave")
            else:
                return self.m.go(
                    v, self.out, self.yaw, self.tip, close, 0.05 if self.high and self.outer else 0.21
                )
        if self.state == "leave":
            top = target(self.out, max(self.ceiling, max(self.original[[i] + self.near, 2]) + 52))
            if self.near and hand[2] < max(e.pos[self.near, 2]) + 23.0 and self.age < 62:
                # Avoid the inward arc of a single long joint interpolation.
                top[2] = min(top[2], hand[2] + (11.0 if self.last_clearance > 1.0 else 4.0))
                return self.m.go(v, top, self.yaw, self.tip, close, 0.20, precision=True)
            if hand[2] > top[2] - 8 or self.age >= (80 if self.near else 40):
                self.change("verify")
            else:
                return self.m.go(v, top, self.yaw, self.tip, close, 0.43)
        if self.state == "verify":
            self.quiet = self.quiet + 1 if e.clear(i) and e.quiet[i] else 0
            if self.quiet >= 6 or self.age > 28:
                self.done = True
            return v.action(v.last, self.outer and e.hand[0, 3] > 250 and e.hand[2, 3] < 194)
        raise RuntimeError(self.state)


def choose_push(v, g, status, attempts):
    """Select a bounded single-axis correction for the *whole* partial wall.

    A rejected push is handled by the grasp/repair planner. Only the observed
    physical task can confirm the result after unloading and withdrawal.
    """
    e = v.e
    if e.grip != -1:
        return None
    if np.any(~e.quiet[:8]):
        return None
    ids = status.ids
    valid = [k for k, i in enumerate(ids) if i >= 0]
    options = []
    for k in valid:
        if status.valid[k] or set(status.issues[k]) - {"gap", "row", "grid", "layer"}:
            continue
        keys = (
            (k, g.side[k])
            if g.side[k] >= 0
            and ids[g.side[k]] >= 0
            and ("gap" in status.issues[k] or "row" in status.issues[k])
            else (k,)
        )
        for a in keys:
            body = ids[a]
            origin = e.pos[body]
            carry = [ids[u] for u in g.upper[a] if ids[u] >= 0]
            if len(carry) > 2 or len(carry) > 1 and max(e.pos[carry, 2]) > 76:
                continue
            if any(not e.clear(b) for b in carry):
                continue
            # Counter axial offset while respecting the actual supporting center.
            ref = g.sites[a, :2].copy()
            l = g.below[a]
            if l >= 0 and ids[l] >= 0:
                ref += 0.65 * (e.pos[ids[l], :2] - ref)
            diff = ref - origin[:2]
            if len(keys) > 1 and status.gap[k] > g.tol.gap:
                diff[1] = status.gap[k] * (1.0 if a == k else -1.0)
            axis = 1 if len(keys) > 1 and status.gap[k] > g.tol.gap else int(abs(diff).argmax())
            amount = abs(diff[axis])
            if not 0.50 <= amount <= 6.5:
                continue
            sign = 1 if diff[axis] > 0 else -1
            unit = (sign, 0) if not axis else (0, sign)
            ahead = []
            behind = []
            for b, q in enumerate(e.pos):
                if b in carry or q[2] < origin[2] - 23:
                    continue
                if abs(q[1 - axis] - origin[1 - axis]) < 26:
                    step = sign * (q[axis] - origin[axis])
                    if step > 0:
                        ahead.append(step)
                    else:
                        behind.append(-step)
            if min(behind, default=100) < 48:
                continue
            if origin[2] > 62 and not axis and len(carry) == 1:
                method = "face" if sign > 0 else "back"
            elif origin[2] > 62 and axis and len(carry) == 1:
                method = "face" if min(ahead, default=200) > 85 else "back"
                if method == "back" and min(behind, default=130) < 82:
                    continue
            elif axis and len(carry) > 1:
                if sum(1 for z in ahead if z < 85) != 1 or min(ahead) > 37:
                    continue
                method = "face"
            elif axis or sign < 0:
                if len(carry) > 1 or min(behind, default=130) < 81:
                    continue
                method = "back"
            else:
                if min(ahead, default=120) < 89:
                    continue
                method = "face"
            if axis and min(ahead, default=200) < 29 + amount - 1:
                continue
            if attempts.get((body, unit), 0) >= 2:
                continue
            shift = np.array(unit) * amount
            before = []
            after = []
            for b in carry:
                idx = ids.index(b)
                x = e.pos[b, :2] - g.sites[idx, :2]
                before.append(norm(x))
                after.append(norm(x + shift))
            # An accurate global position can still be misaligned on
            # a support near the edge of its allowed footprint. Permit
            # trading some grid accuracy for a stable interface, but only
            # if all predicted center errors stay within the grid bound.
            layer_gain = 0.0
            if l >= 0 and ids[l] >= 0 and "layer" in status.issues[a]:
                pair = origin[:2] - e.pos[ids[l], :2]
                layer_gain = norm(pair) - norm(pair + shift)
            target_gain = layer_gain > 0.55 and max(after) < g.tol.grid - 0.25
            if max(after) > g.tol.grid + 0.45 or (max(after) > max(before) + 0.8 and not target_gain):
                continue
            label = (
                "loaded" if len(carry) > 1 else "neighbor" if a != k else "gap" if axis else "offset"
            )
            cost = max(after) - max(before) + 0.5 * (len(carry) - 1) + attempts.get((body, unit), 0)
            options.append((cost, a, Push(body, unit, float(amount), method, label)))
    return min(options, key=lambda x: x[:2]) if options else None


class Reseat:
    """Restore a missing top-face contact with a bounded vertical pad stroke.

    No altered tolerances. The independent scorer can still reject a visually
    correct column if support is missing after withdrawal.
    """

    def __init__(self, v, i):
        self.i = i
        self.initial = v.e.pos.copy()
        self.goal = target(self.initial[i], self.initial[i, 2] + 14.5)
        self.m = Motion()
        self.offset = (3.7, 0.4, 6.12)
        self.age = 0
        self.state = "above"
        self.done = False
        self.peak = 0.0
        self.depth = 6.0
        self.result = None
        self.start = v.i

    def change(self, state):
        self.state = state
        self.age = 0

    def act(self, v):
        self.age += 1
        e = v.e
        finger = e.hand[:3, 3] + e.hand[:3, :3] @ self.offset
        xy = norm(finger[:2] - self.goal[:2])
        h = finger[2] - self.goal[2]
        self.peak = max(self.peak, float(e.load.max()) * 240)
        if self.state not in ("retreat", "check"):
            if (
                e.touched
                or np.max(abs(self.initial[:8] - e.pos[:8])) > 0.65
                or self.peak > 0.85
                or v.i - self.start >= 172
            ):
                self.result = "touch" if e.touched else "guard"
                self.change("retreat")
        if self.state == "above":
            if h >= 20.0 and xy < 4.0 and self.age > 9:
                self.change("lower")
            else:
                return self.m.go(
                    v,
                    target(self.goal, self.goal[2] + 27),
                    0.0,
                    self.offset,
                    False,
                    0.34,
                    precision=True,
                )
        if self.state == "lower":
            if 2 < h < 9 and xy < 1.5 and self.age > 16:
                self.change("probe")
            else:
                return self.m.go(
                    v,
                    target(self.goal, self.goal[2] + 5),
                    0.0,
                    self.offset,
                    False,
                    0.12,
                    precision=True,
                )
        if self.state == "probe":
            self.depth = max(-0.28, self.depth - 0.17)
            return self.m.go(
                v,
                target(self.goal, self.goal[2] + self.depth),
                0.0,
                self.offset,
                False,
                0.05,
                precision=True,
            )
        if self.state == "retreat":
            if h > 28 or self.age > 45:
                self.change("check")
            else:
                return self.m.go(v, target(self.goal, self.goal[2] + 44), 0.0, self.offset, False, 0.25)
        if self.state == "check":
            if self.age >= 10:
                self.done = True
            return v.action(v.last, False)


def row_press(v, g, s, attempts):
    """Predict transmission through a contiguous row before pushing either end.

    A small yaw or slide can move every cube on one side of an interior gap.
    Pushing a single inner cell from outside the wall cannot reach that face.
    Compare the two exposed ends. Only accept motion with positive predicted
    whole-row progress and clear travel. The controller rechecks after contact.
    """
    if v.e.grip != -1:
        return None
    base = [k for k, (_, h) in enumerate(g.cells) if h == 0 and s.ids[k] >= 0]
    if len(base) < 3:
        return None
    if not any(any(key in s.issues[k] for key in ("row", "grid", "gap")) for k in base):
        return None
    if len(base) < 2 or any(g.cells[b][0] != g.cells[a][0] + 1 for a, b in zip(base, base[1:])):
        return None
    e = v.e
    ids = [s.ids[k] for k in base]
    if not e.quiet[ids].all() or any(e.on[i] != 1 << TABLE for i in ids):
        return None
    if any(
        i not in ids and e.pos[i, 2] > 29 and abs(e.pos[i, 0] - v.params.layout.copy[0]) < 50
        for i in range(8)
    ):
        return None
    y = e.pos[ids, 1] - g.sites[base, 1]
    gap = np.maximum(0.0, np.array(s.gap)[base[1:]])
    cost = lambda y, gaps: float(
        3 * max(abs(y)) + np.mean(abs(y)) + 4 * np.maximum(0.0, gaps - 0.3).sum()
    )
    now = cost(y, gap)
    best = None
    for sign, key in ((-1, 0), (1, -1)):
        body = ids[key]
        axis = (0, sign)
        if attempts.get((body, axis), 0) >= 2:
            continue
        outside = (e.pos[:8, 1] - e.pos[body, 1]) * sign
        mask = (outside < -10) & (outside > -88) & (abs(e.pos[:8, 0] - e.pos[body, 0]) < 30)
        if mask.any():
            continue
        # Gaps consume travel before force can propagate to the next cube.
        cum = np.r_[0, np.cumsum(gap if sign < 0 else gap[::-1])]
        if sign > 0:
            cum = cum[::-1]
        for dist in np.arange(0.75, 6.76, 0.25):
            travel = sign * np.maximum(0.0, dist - cum)
            after = y + travel
            newgap = np.maximum(0.0, gap + travel[:-1] - travel[1:])
            score = cost(after, newgap) + 0.08 * dist + 0.2 * attempts.get((body, axis), 0)
            if score > now - 0.45 or max(abs(after)) > max(2.75, max(abs(y))):
                continue
            if best is None or score < best[0]:
                best = (score, base[key], Push(body, axis, float(dist), "back", "row"))
    return best


class HeldSlide:
    """Restore a single displaced base using the side of the incoming base.

    The incoming cube is genuinely grasped on both pads. The neighbor
    slides on the table. Require support again before unloading the new
    cube. This event is separate from a free-pad nudge.
    """

    @staticmethod
    def plan(v, i, j, target, sign):
        e = v.e
        if j < 0 or e.grip != i or not e.support(j, TABLE) or not e.clear(j):
            return None
        other = e.pos[j]
        riders = []
        for b, pt in enumerate(e.pos[:8]):
            if b in (i, j) or norm(pt[:2] - other[:2]) >= 40.0:
                continue
            if (
                not riders
                and e.support(b, j)
                and e.clear(b)
                and norm(pt[:2] - other[:2]) < 1.9
                and abs(pt[2] - other[2] - 29.0) < 1.0
            ):
                riders.append(b)
            else:
                return None
        error = sign * (other[1] - target[1]) + 29.0
        xerror = abs(other[0] - target[0])
        if not 1.25 < error < 5.8 or xerror > 2.1 or pose_angles(e.rot[[j]])[0][0] > 1.8:
            return None
        return HeldSlide(v, i, j, target, sign, error, riders)

    def __init__(self, v, i, j, target, sign, error, riders):
        d = v.params.dynamics
        self.i, self.j = i, j
        self.start = v.i
        self.target = target.copy()
        self.axis = float(sign)
        self.origin = v.e.pos[:8].copy()
        self.distance = error
        self.lead = self.axis * (self.origin[i, 1] - target[1])
        self.start_lead = self.lead
        self.pair = min(i, j), max(i, j)
        self.peak = 0.0
        self.count = 0
        self.travel = 0.0
        self.reason = None
        self.max_step = 0.0
        self.mu = 0.225 * (d.wood + d.table)
        self.riders = riders
        self.elevation = 0.0
        self.max_slip = 0.0
        self.breakaway = self.mu * 0.00981 * sum(v.mass[[j] + riders])
        self.speed = 0.155 * np.clip((self.mu / 0.45) * (d.damping[0] / d.k[0]) ** 0.25, 0.65, 1.2)
        self.speed /= np.sqrt(1 + len(riders))
        self.lag = d.delay + (d.servo_ticks + 12) / 8.0
        self.margin = self.speed * self.lag
        self.old = error
        self.slow = 0

    def update(self, v):
        e = v.e
        p = e.pos[self.i]
        b = e.pos[self.j]
        age = v.i - self.start
        gap = self.axis * (p[1] - b[1]) - 29.0
        self.travel = self.axis * (self.origin[self.j, 1] - b[1])
        left = self.distance - self.travel
        force = v.side_loads.get(self.pair, 0.0)
        self.peak = max(self.peak, force)
        self.count += int(force > 0)
        ahead = max(0.0, self.old - left) * self.lag
        self.old = left
        drift = abs(b[0] - self.origin[self.j, 0])
        ok = e.support(self.i, TABLE) and e.support(self.j, TABLE)
        tilt = max(pose_angles(e.rot[[self.i, self.j] + self.riders])[0])
        for top in self.riders:
            self.max_slip = max(
                self.max_slip, norm((e.pos[top] - b) - (self.origin[top] - self.origin[self.j]))
            )
        if self.max_slip > 0.82 or any(not e.support(r, self.j) or not e.clear(r) for r in self.riders):
            self.reason = "rider moved"
            ok = False
        elif e.grip != self.i or not e.clear(self.j):
            self.reason = "unexpected jaw contact"
        elif tilt > 4.0 or drift > 1.1 or abs(b[2] - 14.5) > 1.1:
            self.reason = "off axis"
        elif force > max(0.85, 14 * self.breakaway):
            self.reason = "contact limit"
        elif left < -0.2:
            self.reason = "brake"
        elif age > (165 if hasattr(self, "row_slots") else 145 if self.riders else 116):
            self.reason = "time"
        elif abs(gap) < 0.32 and (left < 0.4 or left - ahead < 0.25 and left < 1.0) and age >= 6:
            self.reason = "aligned"
        elif self.lead < -0.6 and age > 51 and self.count > 3:
            self.reason = "no more lead"
        # Lead is a bounded commanded pad advance. The normal impulse and
        # observed cube movement, not the request, determine actual travel.
        if self.reason is None:
            step = min(self.speed, max(0.0, left / 4.0), 0.5)
            if force > 3.8 * self.breakaway or ahead > left:
                step = 0.0
            self.max_step = max(self.max_step, step)
            self.lead = max(-0.75, self.lead - step)
        command = self.target.copy()
        command[1] += self.axis * self.lead
        command[0] += 0.38
        command[2] += self.elevation if self.elevation else 0.28
        seated = ok and abs(gap) < 0.70 and abs(p[0] - command[0]) < 2.2 and abs(left) < 2.7
        return command, seated

    def record(self, v):
        return dict(
            start=self.start,
            stop=v.i,
            held=self.i,
            body=self.j,
            axis=[0.0, -self.axis],
            reason=self.reason,
            distance=self.distance,
            travel=self.travel,
            peak_side_N=self.peak,
            contact_controls=self.count,
            planned_advance=self.start_lead - self.lead,
            max_step=self.max_step,
            nominal_static_N=self.breakaway,
            riders=self.riders,
            elevation=self.elevation,
            max_relative_slip=self.max_slip,
            lag=self.lag,
            original=self.origin.tolist(),
            shift=(v.e.pos[:8] - self.origin).tolist(),
        )


def upper_row_press(v, g, status, attempts):
    """Plan coupled motion along a supported row, including worst layer error.

    Consider end pushes with small deviations in stopping distance. A narrow
    gap alone cannot justify driving the far end of the row outside the grid.
    The physical wall is never edited to evaluate these candidates.
    """
    if max(v.params.dynamics.sigma) > 1.0 or v.e.grip >= 0:
        return None
    e = v.e
    tol = g.tol
    best = None
    for height in (1, 2, 3):
        runs = []
        for k, (column, z) in enumerate(g.cells):
            if z != height or status.ids[k] < 0:
                continue
            if not runs or g.cells[runs[-1][-1]][0] + 1 != column:
                runs.append([])
            runs[-1].append(k)
        for cells in runs:
            if len(cells) < 2 or not any(
                "gap" in status.issues[k] or "row" in status.issues[k] for k in cells
            ):
                continue
            if any(set(status.issues[k]) - {"grid", "row", "layer", "gap"} for k in cells):
                continue
            ids = [status.ids[k] for k in cells]
            under = [status.ids[g.below[k]] for k in cells]
            if min(under) < 0 or not e.settled(ids + under, tol.settle):
                continue
            if any(not e.support(j, b) for j, b in zip(ids, under)) or any(
                mask & (1 << j) for j in ids for mask in e.on[:8]
            ):
                continue
            grid = e.pos[ids, :2] - g.sites[cells, :2]
            relative = e.pos[ids, :2] - e.pos[under, :2]
            gaps = np.maximum(0.0, np.array(status.gap)[cells[1:]])

            def objective(movement):
                x = grid[:, 0]
                y = grid[:, 1] + movement
                gap = np.maximum(0.0, gaps + movement[:, :-1] - movement[:, 1:])
                pos = np.hypot(x, y)
                layer = np.hypot(relative[:, 0], relative[:, 1] + movement)
                row = np.hypot(np.diff(x), np.diff(y, axis=1))
                violation = (
                    np.maximum(0.0, pos - tol.grid).sum(1)
                    + np.maximum(0.0, layer - tol.layer).sum(1)
                    + np.maximum(0.0, row - tol.row).sum(1)
                    + 2.5 * np.maximum(0.0, gap - tol.gap).sum(1)
                )
                return (
                    12.0 * violation
                    + 1.3 * layer.max(1)
                    + 0.55 * pos.max(1)
                    + 0.25 * layer.mean(1)
                    + 0.9 * np.maximum(0.0, gap - 0.25).sum(1)
                )

            score_now = objective(np.zeros((1, len(cells))))[0]
            for side, edge in ((-1, 0), (1, -1)):
                body = ids[edge]
                retries = attempts.get((body, (0, side)), 0)
                if retries >= 2:
                    continue
                delta = (e.pos[:8] - e.pos[body]) * np.array([1.0, side, 1.0])
                if np.any(
                    (delta[:, 1] < -9.0)
                    & (delta[:, 1] > -92.0)
                    & (abs(delta[:, 0]) < 34.0)
                    & (delta[:, 2] > -17.0)
                ):
                    continue
                dist = np.arange(0.65, 5.91, 0.15)
                free = np.r_[0.0, np.cumsum(gaps if side < 0 else gaps[::-1])]
                if side > 0:
                    free = free[::-1]
                candidates = np.stack([dist - 0.35, dist, dist + 0.50])
                shift = side * np.maximum(0.0, candidates[:, :, None] - free)
                score = objective(shift.reshape(-1, len(cells))).reshape(3, -1)
                cost = 0.62 * score[1] + 0.38 * score.max(0) + 0.09 * dist + 0.24 * retries
                j = int(cost.argmin())
                if cost[j] >= score_now - 0.32:
                    continue
                choice = (
                    float(cost[j] - score_now),
                    cells[edge],
                    Push(body, (0, side), float(dist[j]), "back", "upper row"),
                )
                if best is None or choice[0] < best[0]:
                    best = choice
    return best
