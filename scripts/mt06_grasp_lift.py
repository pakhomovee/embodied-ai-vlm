"""One bounded MT-06 red-cube pickup in home policy coordinates. No device I/O."""
import time

import cv2 as cv
import numpy as np

from scripts.lift_reset_path import heights
from scripts.verify_follower_pose import gripper


class GraspStop(RuntimeError):
    """Stop sending targets. Torque and manual release remain with the TA console."""


class HoldComplete(Exception):
    """The measured arm held its position. Object height needs independent scoring."""


def vertical(q, dz, *, flex_cap=None):
    """Translate the pinch point in mm. Preserve pitch until wrist flex runs out."""
    def pinch(pose):
        wrist = gripper(pose)
        return wrist[:3, 3] + 7 * wrist[:3, 0] - 94 * wrist[:3, 2]

    out = q.astype(float, copy=True)
    target = pinch(q)
    target[2] += dz
    # Shoulder, elbow and wrist flex have parallel axes in the SO-101 URDF.
    # Compensate at the wrist to keep their sum fixed.
    capped = False
    for _ in range(8):
        xyz = pinch(out)
        delta = target - xyz
        if np.linalg.norm(delta) < .001:
            return out
        columns = []
        for j in (1, 2):
            perturbed = out.copy()
            perturbed[j] += .01
            if not capped:
                perturbed[3] -= .01
            columns.append((pinch(perturbed) - xyz) / .01)
        change, _, rank, _ = np.linalg.lstsq(np.array(columns).T, delta, rcond=1e-4)
        if rank != 2 or np.max(abs(change)) > 12:
            break
        out[1:3] += change
        if not capped:
            out[3] -= change.sum()
            if flex_cap is not None and out[3] > flex_cap:
                out[3] = flex_cap
                capped = True
    raise GraspStop("No bounded vertical path at this pose.")


def plan_ascent(start, distance, bounds):
    """Check the entire lift before sending its first waypoint."""
    lo, hi, slew = bounds
    path = [start.copy()]
    if distance <= 0 or distance % 2:
        raise ValueError("Ascent distance must be a positive multiple of 2 mm")
    for _ in range(int(distance / 2)):
        q = vertical(path[-1], 2., flex_cap=max(start[3], 92.))
        if (np.max(abs((q - path[-1])[:5]) / slew[:5]) > 1
                or np.any(q[:5] < lo[:5]) or np.any(q[:5] > hi[:5])
                or abs(sum(q[1:4] - start[1:4])) > 10):
            raise GraspStop("Vertical path exceeds the assisted motion envelope.")
        path.append(q)
    return np.array(path)


def wrist_patch(rgb):
    """Centroid and area in the 192 x 144 remapped wrist view, or None."""
    small = cv.resize(rgb, (192, 144), interpolation=cv.INTER_AREA).astype(np.int16)
    r, g, b = cv.split(small)
    mask = ((r > 65) & (r - np.maximum(g, b) > np.maximum(35, r * .34))).astype(np.uint8)
    n, _, stats, centers = cv.connectedComponentsWithStats(mask)
    if n < 2:
        return None
    i = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])
    x, y = centers[i]
    area = int(stats[i, cv.CC_STAT_AREA])
    if 900 <= area <= 18000 and 34 < x < 166 and 25 < y < 134:
        return float(x), float(y), area
    return None


def lower_tip(q):
    return float(min(heights(q)))


class GraspAndLift:
    """Retain the released jaw regulator. Use only sensor inputs for phase changes."""

    FLOOR_MM = 7.
    RISE_MM = 70.
    HOLD_S = 3.25
    MAX_INTERVAL = .25

    # Percentage points of encoder travel. The bit estimates a loaded grip,
    # independent of the CLOSE bit used by the released MT-06 decoder.
    MIN_SEATED_GAP = 1.4
    MIN_CARRY_GAP = 1.
    MIN_VISUAL_GAP = .5
    PROBE_MM = 10.
    PROBE_REQUIRED_MM = 5.
    PROBE_MAX_MM = 18.
    PROBE_INCREMENT_MM = 4.

    def __init__(self, *, clock=time.monotonic, report=None):
        self.clock = clock
        self.report = report
        self.reset()

    def reset(self):
        self.phase = "approach"
        self.last = self.since = self.seated = self.stable = None
        self.anchor = self.patch = self.reference = None
        self.open_patch = self.candidate = None
        self.pickup_patch = self.close_source = None
        self.visual_grip = self.probing = False
        self.start_tip = self.probe_sample = None
        self.probe_limit = self.PROBE_MM
        self.gripping_tight = False
        self.rise = 0.

    def transition(self, phase, now, step, q):
        self.phase = phase
        self.since = now
        self.report_state(step, q)

    def report_state(self, step, q):
        if self.report:
            tip = lower_tip(q)
            self.report(phase=self.phase, close_source=self.close_source, step=step, jaw_pct=round(float(q[5]), 2),
                        tip_mm=round(tip, 2), rise_mm=round(self.rise, 2),
                        measured_rise_mm=None if self.start_tip is None else round(tip - self.start_tip, 2),
                        probe_limit_mm=self.probe_limit if self.probing else None,
                        previous_jaw_pct=round(self.previous_jaw, 2),
                        jaw_gap_pct=round(float(q[5]) - self.previous_jaw, 2),
                        visual_grip=self.visual_grip, probing=self.probing,
                        gripping_tight=self.gripping_tight)

    def stop(self, reason):
        self.gripping_tight = False
        self.phase = "stopped"
        raise GraspStop(reason + " No further commands. The arm may still hold its last target.")

    def loaded(self, q):
        """Compare readback to the last issued target, never the next prediction."""
        gap = self.MIN_CARRY_GAP if self.gripping_tight else self.MIN_SEATED_GAP
        upper = 35. if self.gripping_tight else 34.
        return bool(18.5 <= q[5] <= upper and q[5] - self.previous_jaw >= gap)

    def small_gap(self, q):
        return bool(abs(self.previous_jaw - 17.) <= .05
                    and self.previous_jaw + self.MIN_VISUAL_GAP <= q[5] < 18.5)

    def seated_patch(self):
        # On the fitted left wrist view the moving jaw sweeps right to left.
        # A large red object already stationary in the background is insufficient.
        x, y, area = self.patch
        return (self.open_patch[0] - x >= 192 * .10 and 64 <= x <= 104
                and 36 <= y <= 96 and area >= 192 * 144 / 4)

    def patch_matches(self, reference, distance, fraction):
        x, y, area = reference
        u, v, pixels = self.patch
        return np.hypot(u - x, v - y) <= distance and abs(pixels / area - 1.) <= fraction

    def pickup_ready(self, q):
        """Two consecutive remapped views of the red cube in the open jaw sweep."""
        previous = self.pickup_patch
        self.pickup_patch = None
        if self.patch is None or not 42 <= q[5] <= 51 or not 1 <= lower_tip(q) <= 15:
            return False
        x, y, area = self.patch
        if not (110 <= x <= 150 and 60 <= y <= 96 and 5500 <= area <= 10000):
            return False
        self.pickup_patch = self.patch
        return previous is not None and self.patch_matches(previous, 8., .10)

    def check_closure(self, q, command, now, step, bounds):
        if now - self.since > 1.2:
            self.transition("stopped", now, step, q)
            self.stop(f"No tight grip. Jaw {q[5]:.2f}%, target {self.previous_jaw:.2f}%. Lift cancelled.")
        if self.seated is None and command[5] <= 17.05:
            self.seated = now
        if self.seated is None or now - self.seated < .20:
            return

        # A moving jaw lags the decoder even on an empty close. Require a
        # settled arm, sustained resistance and a fresh wrist view together.
        # Small encoder gaps overlap the earlier slipping grasp. Only accept
        # them with a centered pickup in two consecutive post-close views.
        visual = self.small_gap(q)
        if visual:
            if not self.seated_patch():
                self.candidate = self.stable = None
                return
            if self.candidate is None or not self.patch_matches(self.candidate, 4., .10):
                self.stable = None
                if step % 5 != 1:
                    return
                self.candidate = self.patch
        elif not self.loaded(q):
            self.candidate = self.stable = None
            return
        elif self.candidate is not None:
            self.candidate = None
            self.stable = None
        if (self.stable is None or np.max(abs(q[:5] - self.sample[:5])) > 1.
                or abs(q[5] - self.sample[5]) > (.25 if visual else .5)):
            self.stable = now
            self.sample = q.copy()
            return
        if now - self.stable < (.18 if visual else .12) or step % 5 != 1:
            return
        self.path = plan_ascent(self.anchor, self.RISE_MM, bounds)
        self.stable = None
        self.reference = self.patch
        self.visual_grip = self.probing = visual
        self.seated_jaw = q[5]
        self.start_tip = lower_tip(q)
        self.probe_sample = q.copy()
        self.gripping_tight = True
        self.transition("lifting", now, step, q)

    def check_probe(self, q, step):
        """Advance only on fresh grip evidence and measured upward progress."""
        if self.rise < self.probe_limit or step % 5 != 1:
            return
        tip = lower_tip(q)
        if tip - self.start_tip >= self.PROBE_REQUIRED_MM:
            self.probing = False
        elif (self.probe_limit < self.PROBE_MAX_MM
              and tip - lower_tip(self.probe_sample) >= 1.5
              and np.all(self.probe_sample[1:3] - q[1:3] >= .15)):
            # The loaded shoulder and elbow can trail the wrist. Permit a
            # short continuation of the preflighted path only when BOTH
            # have risen since the last increment. Never reuse that motion.
            self.probe_limit = min(self.PROBE_MAX_MM, self.probe_limit + self.PROBE_INCREMENT_MM)
            self.probe_sample = q.copy()
        else:
            return
        self.report_state(step, q)  # Keep the original overall lift deadline.

    def check_carry(self, q, now, step):
        # Even a constant encoder reading can accompany a slipping cube.
        if self.visual_grip:
            loaded = self.small_gap(q) and abs(q[5] - self.seated_jaw) <= .5
            retained = self.patch_matches(self.reference, 8., .15)
        else:
            loaded = self.loaded(q)
            retained = self.patch_matches(self.reference, 12., .20)
        if not loaded:
            reason = "Grip feedback lost."
        elif not retained:
            reason = "Red cube shifted in the wrist view."
        else:
            return
        self.gripping_tight = False
        self.transition("stopped", now, step, q)
        self.stop(reason)

    def update(self, q, previous, proposal, close, wrist, step, bounds, *, arm_goal, decoder=None):
        """One command, without sleeps, blocking retries, auto-release or simulator state."""
        now = self.clock()
        if self.phase in ("stopped", "complete"):
            self.stop("Attempt already ended.")
        if self.last is None:
            self.since = now
        dt = now - self.last if self.last is not None else 0.
        self.last = now
        if not 0 <= dt <= self.MAX_INTERVAL:
            self.stop("Grasp feedback interrupted.")
        if not np.isfinite(q).all() or not np.isfinite(proposal).all() or not np.isfinite(previous).all():
            self.stop("Non-finite grip observation or target.")
        self.previous_jaw = float(previous[5])
        if step % 5 == 1:
            self.patch = wrist_patch(wrist)
        if lower_tip(q) < 1:
            self.stop("Estimated fingertip clearance below 1 mm.")
        command = proposal.astype(float, copy=True)
        lo, hi, slew = bounds
        if self.phase == "approach":
            if now - self.since > 6.0:
                self.stop("No policy CLOSE or stable wrist pickup within the approach window.")
            # Project the *absolute* goal before slew limiting. Re-projecting an
            # already limited command every cycle would accumulate wrist tilt.
            margin = min(lower_tip(command), lower_tip(np.r_[command[:5], 17.]))
            if margin < self.FLOOR_MM:
                command[:5] = np.clip(arm_goal, lo[:5], hi[:5])
                floor = min(lower_tip(np.r_[command[:5], jaw]) for jaw in (17., 21., 26., 34., 46.))
                command = vertical(command, max(0., self.FLOOR_MM + .5 - floor))
                delta = command[:5] - previous[:5]
                command[:5] = previous[:5] + delta / max(1., np.max(abs(delta) / slew[:5]))
            # Only replan frames are remapped. Never count the intervening
            # raw camera frames as additional evidence of alignment.
            if not close and decoder is not None and step % 5 == 1 and self.pickup_ready(q):
                command[5] = decoder.target(previous[5], q[5], close=True, step=step - 1)
                self.close_source = "wrist"
                close = True
            if close:
                self.close_source = self.close_source or "policy"
                if self.patch is None or not 34 <= q[5] <= 51 or lower_tip(q) > 30:
                    self.stop("Close request outside the red cube pickup window.")
                self.anchor = command.copy()
                self.open_patch = self.patch
                self.transition("closing", now, step, q)
        else:
            if np.max(abs(q[:5] - previous[:5])) > 6:
                self.stop("Arm fell behind the grasp target.")
            command[:5] = self.anchor[:5]
            if self.patch is None:
                self.stop("Red cube lost in the wrist view.")
            if not close:
                self.stop("MT-06 CLOSE intent lost.")
            if self.phase == "closing":
                self.check_closure(q, command, now, step, bounds)
            elif self.phase in ("lifting", "holding"):
                self.check_carry(q, now, step)
                if self.phase == "lifting":
                    if now - self.since > 3.0:
                        self.transition("stopped", now, step, q)
                        self.stop(f"Lift timed out. Commanded {self.rise:.1f} mm, "
                                  f"estimated fingertip rise {lower_tip(q) - self.start_tip:.1f} mm.")
                    if self.probing:
                        self.check_probe(q, step)
                    ceiling = self.probe_limit if self.probing else self.RISE_MM
                    advance = min(2., 50 * dt, ceiling - self.rise)
                    self.rise += advance
                    i = min(int(self.rise / 2), len(self.path) - 2)
                    blend = self.rise / 2 - i
                    command[:5] = (1 - blend) * self.path[i, :5] + blend * self.path[i+1, :5]
                    self.anchor = command.copy()
                    if self.rise >= self.RISE_MM and lower_tip(q) >= 60:
                        if self.stable is None or np.max(abs(q[:5] - self.sample[:5])) > .3:
                            self.stable = now
                            self.sample = q.copy()
                        elif now - self.stable >= .15:
                            self.hold_pose = gripper(q)
                            self.transition("holding", now, step, q)
                else:
                    pose = gripper(q)
                    shift = np.linalg.norm(pose[:3, 3] - self.hold_pose[:3, 3])
                    cos_angle = (np.sum(pose[:3, :3] * self.hold_pose[:3, :3]) - 1.) / 2
                    if lower_tip(q) < 58 or shift > 3 or cos_angle < np.cos(np.deg2rad(3)):
                        self.stop("Arm moved outside the hold window.")
                    if now - self.since >= self.HOLD_S:
                        self.transition("complete", now, step, q)
                        raise HoldComplete

        if (not np.isfinite(command).all() or np.any(command < lo - 1e-5)
                or np.any(command > hi + 1e-5) or np.any(abs(command - previous) > slew + 1e-5)
                or lower_tip(command) < self.FLOOR_MM - .05):
            self.stop("Grasp trajectory outside the joint, slew or clearance limits.")
        return command.astype(np.float32)
