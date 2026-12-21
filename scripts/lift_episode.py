"""Home Lift feedback controller and local, operator-held episode."""

import struct
import time
from collections import deque

import cv2 as cv
import numpy as np

from console.mt06_b.arm_limits import LIMITS
from scripts.check_course_home import check_cube
from scripts.check_home_lift import normalized, rectify
from scripts.home_motor_check import LIMIT, SPEED, check_feedback, read, require
from scripts.lift_home import require_course_reset
from scripts.measure_follower import JOINTS
from scripts.verify_follower_pose import gripper

# Home Lift only, in existing console units. Stay clear of mechanical limits.
SPACE = LIMITS.workspace
LIFT = LIMITS.lift
LO = np.array(SPACE.lower)
HI = np.array(SPACE.upper)
HORIZON_S = LIFT.horizon_s
CONTROL_HZ = LIFT.rate_hz
STRIDE = LIFT.stride
MAX_LEAD = LIFT.lead_ticks
MAX_LAG = LIFT.lag_ticks
STALL_S = LIFT.stall_s


def command(q):
    return struct.pack("<HHH", int(q), 0, SPEED)


class JointTargetLimit(RuntimeError):
    """A proposed step would cross a joint bound. Never used for feedback errors."""

    def __init__(self, requested, limited):
        self.requested = requested.copy()
        self.limited = limited.copy()
        names = [JOINTS[i] for i in np.flatnonzero(requested != limited)]
        super().__init__("Lift target at joint limit on " + ", ".join(names))


def check_workspace(angles):
    valid = (LO <= angles) & (angles <= HI)
    if not valid.all():
        i = int(np.flatnonzero(~valid)[0])
        unit = "%" if JOINTS[i] == "gripper" else "°"
        raise RuntimeError(
            f"Outside Lift joint corridor. {JOINTS[i]} at {angles[i]:.3f}{unit}, "
            f"allowed {LO[i]} to {HI[i]}{unit}"
        )
    # Extra rejection check only. The fitted geometry is uncertain, particularly at the table.
    # Bound the tip under both the software and observed wrist references.
    for offset in (np.zeros(5), np.array([6.34, 2.90, -6.85, -3.37, 0])):
        x, y, z, _ = gripper(angles[:5] + offset) @ [-11.11, 3.09, -102.20, 1.0]
        require(
            SPACE.tip_x_mm[0] < x < SPACE.tip_x_mm[1]
            and SPACE.tip_y_mm[0] < y < SPACE.tip_y_mm[1]
            and SPACE.tip_z_mm[0] < z < SPACE.tip_z_mm[1],
            "Outside Lift workspace",
        )


class LiftControl:
    """One bounded control update from a policy proposal and measured encoders. No I/O."""

    def __init__(self, grip, profile, start, first_target):
        self.grip, self.profile = grip, profile
        self.low = np.array([profile[name]["range_min"] for name in JOINTS])
        self.high = np.array([profile[name]["range_max"] for name in JOINTS])
        center = (self.low[:5] + self.high[:5]) / 2
        # Round inward. Rounding 92 degrees to the nearest encoder tick can
        # select 92.044 degrees. The jaw is decoded separately in percent.
        self.arm_min = np.ceil(center + LO[:5] * 4095 / 360).astype(int)
        self.arm_max = np.floor(center + HI[:5] * 4095 / 360).astype(int)
        self.start = start.copy()
        self.goal = start.copy()
        self.first_target = first_target.copy()
        self.started = False
        self.close = False
        self.since = np.full(6, np.nan)
        self.anchor = start.copy()
        self.direction = np.zeros(6, dtype=int)
        self.fraction = np.zeros(5)

    def arm_target_ticks(self, angles):
        return angles * 4095 / 360 + (self.low[:5] + self.high[:5]) / 2

    def limit_step(self, requested):
        limited = requested.copy()
        limited[:5] = np.clip(requested[:5], self.arm_min, self.arm_max)
        if not np.array_equal(requested, limited):
            raise JointTargetLimit(requested, limited)
        return requested

    def observe(self, actual, now):
        """Watch each joint separately. Replanning and motion elsewhere cannot reset a stall."""
        error = self.goal - actual
        lag = abs(error)
        require(lag.max() <= MAX_LAG, f"Tracking error on ID {lag.argmax() + 1}")
        check_workspace(normalized(self.profile, actual))
        # Count two ticks toward the outstanding target as progress. A single
        # tick of encoder jitter must not keep an unresponsive joint alive.
        for j in range(6):
            if lag[j] <= LIFT.stall_ticks:
                self.since[j] = np.nan
                continue
            if np.isnan(self.since[j]) or (actual[j] - self.anchor[j]) * self.direction[j] >= LIFT.progress_ticks:
                self.since[j] = now
                self.anchor[j] = actual[j]
                self.direction[j] = np.sign(error[j])
            require(now - self.since[j] < STALL_S, f"Tracking stop on ID {j + 1} at {lag[j]} ticks")
        if not self.started:
            require(
                np.all(
                    (actual >= np.minimum(self.start, self.goal) - LIFT.startup_ticks)
                    & (actual <= np.maximum(self.start, self.goal) + LIFT.startup_ticks)
                ),
                "Unexpected startup motion",
            )
            self.started = actual[2] <= self.start[2] - LIFT.elbow_progress_ticks
        return lag

    def advance(self, actual, proposal, step):
        q = normalized(self.profile, actual)
        prev = normalized(self.profile, self.goal)
        require(
            proposal.shape == (6,)
            and np.isfinite(proposal).all()
            and np.max(abs(proposal[:5] - q[:5])) < LIFT.proposal_deg,
            "Unexpected target",
        )
        close = bool(proposal[5] > 0)
        require(self.started or not close, "Closure before elbow motion")
        # At the lead limit hold the entire arm together. Poll feedback and
        # continue inference on schedule, without accumulating a command queue.
        if np.max(abs(self.goal - actual)) >= MAX_LEAD:
            return self.goal.copy()
        opening = self.grip.target(prev[5], q[5], close=close, step=step)
        require(np.isfinite(opening), "Invalid gripper opening")
        desired = np.r_[
            self.arm_target_ticks(proposal[:5]),
            self.low[5] + opening * (self.high[5] - self.low[5]) / 100,
        ]
        jaw_bounds = self.low[5] + np.array([17.0, 46.0]) * (self.high[5] - self.low[5]) / 100
        desired[5] = np.clip(desired[5], np.ceil(jaw_bounds[0]), np.floor(jaw_bounds[1]))
        if not self.started:
            # Until measured upward travel, respect the approved first move
            # even if a later policy chunk asks for more travel or a reversal.
            desired = np.clip(
                desired,
                np.minimum(self.start, self.first_target),
                np.maximum(self.start, self.first_target),
            )
        increment = 1 + step % 2
        # Scale the five arm deltas together. Clipping every joint independently
        # changes the direction of the reach. Carry fractions for slow joints.
        delta = desired - self.goal
        arm = delta[:5] * (increment / max(increment, np.max(abs(delta[:5]))))
        arm += np.where(arm * self.fraction > 0, self.fraction, 0)
        change = np.clip(np.rint(np.r_[arm, delta[5]]).astype(int), -increment, increment)
        fraction = np.clip(arm - change[:5], -0.5, 0.5)
        requested = np.clip(self.goal + change, actual - MAX_LEAD, actual + MAX_LEAD)
        self.check_step(requested, actual, increment)
        new = self.limit_step(requested)
        if new is not requested:
            self.check_step(new, actual, increment)
        check_workspace(normalized(self.profile, new))
        self.fraction = np.where(requested[:5] == new[:5], fraction, 0)
        self.close = close
        self.goal = new
        return new

    def check_step(self, new, actual, increment):
        require(
            np.all((self.low + 20 < new) & (new < self.high - 20))
            and np.max(abs(new - self.goal)) <= increment
            and np.max(abs(new - actual)) <= MAX_LEAD,
            "Travel bound",
        )
        if not self.started:
            require(abs((new - self.start)[2:4].sum()) <= LIFT.balance_ticks, "Unbalanced startup motion")


class LiftEpisode:
    def __init__(self, policy, grip, profile, grid, lens, top, hand, reg, report, *, correction=None):
        self.policy, self.grip, self.profile = policy, grip, profile
        self.top, self.hand, self.reg = top, hand, reg
        self.grid, self.lens = grid, lens
        self.report = report
        self.correction = np.zeros(6) if correction is None else np.array(correction, dtype=float)
        require(
            self.correction.shape == (6,)
            and np.isfinite(self.correction).all()
            and not self.correction[4:].any(),
            "Expected four angle offsets with unchanged roll and gripper",
        )
        report["policy_angle_offset_deg"] = self.correction[:5].tolist()
        report["elbow_feedback_columns"] = [
            "seconds",
            "position",
            "velocity_raw",
            "load_raw",
            "current_raw",
            "volts",
            "deg_C",
            "status",
        ]
        report["elbow_feedback"] = []
        report["continuation_started"] = False
        report["decisions"] = []
        report["controller"] = "feedback_from_start"
        self.images = deque(maxlen=4)
        self.states = deque(maxlen=4)
        self.stamps = (0.0, 0.0)
        self.close = False
        self.cube_grid = None

    def sample_elbow(self, pk, port, elapsed):
        b = read(pk, port, 3, 55, 16)

        def number(k):
            return int.from_bytes(b[k : k + 2], "little")

        self.report["elbow_feedback"].append(
            [round(elapsed, 4), number(1), number(3), number(5), number(14), b[7] / 10, b[8], b[10]]
        )
        require(b[0] == 1 and b[10] == 0 and LIMITS.drive.healthy(b[7], b[8]), "Elbow state changed")

    def check_cameras(self):
        a, b = self.top.latest, self.hand.latest
        require(
            a is not None
            and b is not None
            and time.monotonic() - min(a[0], b[0]) < LIFT.camera_age_s
            and abs(a[0] - b[0]) < LIFT.camera_skew_s,
            "Stale camera pair",
        )
        return a, b

    def predict(self, q):
        import torch

        from scripts.mt01_wrist_rollout import history, resized

        a, b = self.check_cameras()
        require(a[0] > self.stamps[0] and b[0] > self.stamps[1], "No new camera pair")
        self.stamps = a[0], b[0]
        self.reg.update(a[1], a[0])
        require(self.reg.valid, "Table registration lost")
        wrist = rectify(b[1], self.lens)
        if self.cube_grid is not None and not self.images:
            target, visible = check_cube(self.reg, a[1], wrist, self.cube_grid)
            require(target.ok and visible, "Cube alignment or left wrist visibility lost at Reset")
        rgb = [resized(cv.cvtColor(f, cv.COLOR_BGR2RGB)) for f in (self.reg.warp(a[1], self.grid), wrist)]
        self.images.append(np.stack(rgb))
        # History is in the model's frame. All motion, including the first
        # target screen, stays in the follower's calibrated frame.
        self.states.append(np.array([*(q + self.correction), self.close], np.float32))
        with torch.inference_mode():
            inputs = torch.from_numpy(history(self.images)[None])
            states = torch.from_numpy(history(self.states)[None, :, None, :])
            raw = self.policy(inputs, states, torch.tensor([0]))[0][0, :STRIDE, 0].numpy()
        require(raw.shape == (STRIDE, 6) and np.isfinite(raw).all(), "Invalid policy output")
        require(time.monotonic() - min(a[0], b[0]) < LIFT.decision_age_s, "Stale decision")
        # The sixth output is the close logit, not a joint angle.
        return raw - self.correction

    @staticmethod
    def held_position(pk, port, goal):
        actual = []
        for i, g in enumerate(goal, 1):
            cfg = read(pk, port, i, 40, 10)
            require(
                cfg[0] == 1 and cfg[2:] == command(g) + struct.pack("<H", LIMIT),
                "Motor settings changed",
            )
            actual.append(check_feedback(pk, port, i))
        return np.array(actual)

    def follow(self, pk, port, start, first_target, held, log, t0, clock, *, screen=None):
        self.report.update(
            continuation_started=True,
            close_requested=False,
            targets_requested=0,
            held_ticks=0,
            elbow_tracked=False,
        )
        control = None
        self.sent_goal = start.copy()
        last = next_tick = clock()
        self.report["lift_started_s"] = round(last - t0, 4)
        deadline = (last if screen is not None else t0) + HORIZON_S
        step = origin = 0
        decision_time = last
        chunk = None
        while step < CONTROL_HZ * HORIZON_S:
            if not held():
                return "operator released"
            now = clock()
            if now >= deadline:
                return "episode deadline"
            require(now - last < LIFT.heartbeat_s, "Lost controller heartbeat")
            last = now
            self.check_cameras()
            if now < next_tick:
                continue
            goal = start if control is None else control.goal
            actual = self.held_position(pk, port, goal)
            self.sample_elbow(pk, port, now - t0)
            log.append([round(now - t0, 4), *goal.tolist(), *actual.tolist()])
            if control is None:
                check_workspace(require_course_reset(actual))
                require(np.max(abs(actual - goal)) <= 5, "Drift at handoff")
            else:
                lag = control.observe(actual, now)
            if chunk is None or step - origin >= STRIDE or now - decision_time > LIFT.chunk_age_s:
                chunk = self.predict(normalized(self.profile, actual))
                origin = step
                decision_time = now
                self.report["policy_calls"] = self.report.get("policy_calls", 0) + 1
                self.report["decisions"].append(
                    {
                        "seconds": round(now - t0, 4),
                        "step": step,
                        "actual": actual.tolist(),
                        "goal": goal.tolist(),
                        "first_prediction": chunk[0].tolist(),
                    }
                )
            if control is None:
                if screen is not None:
                    jaw = self.profile["gripper"]
                    first_target = screen(
                        actual,
                        normalized(self.profile, actual),
                        chunk,
                        self.grip,
                        jaw["range_max"] - jaw["range_min"],
                        full=True,
                    )
                    self.report.update(target=first_target.tolist(), first_prediction=chunk[0].tolist())
                # First inference can take long enough for a fault or drift.
                confirmed = self.held_position(pk, port, goal)
                require_course_reset(confirmed)
                require(np.max(abs(confirmed - actual)) <= 2, "Arm moved during first prediction")
                control = LiftControl(self.grip, self.profile, actual, first_target)
                control.goal = goal.copy()
                actual = confirmed
                lag = control.observe(actual, now)
                self.report["handoff_verified"] = True
            self.report["elbow_tracked"] = bool(control.started)
            proposal = chunk[step - origin]
            try:
                new = control.advance(actual, proposal, step)
            except JointTargetLimit as limit:
                # Cancel all six axes together. The normal stop path verifies
                # the drives again and freezes the measured pose under watch.
                # Never turn a feedback or tracking fault into a normal stop.
                self.report["target_limit"] = {
                    "step": step + 1,
                    "reason": str(limit),
                    "policy": proposal.tolist(),
                    "actual_ticks": actual.tolist(),
                    "last_sent_ticks": self.sent_goal.tolist(),
                    "requested_ticks": limit.requested.tolist(),
                    "limited_ticks": limit.limited.tolist(),
                }
                new = None
            if not held():
                return "operator released"
            self.check_cameras()
            require(clock() - now < LIFT.write_s, "Controller delay")
            if new is None:
                return "joint target limited"
            for i in (3, 4, 2, 1, 5, 6):
                if clock() >= deadline:
                    return "episode deadline"
                require(clock() - now < LIFT.command_s, "Command timeout")
                if goal[i - 1] != new[i - 1]:
                    payload = command(new[i - 1])
                    status, error = pk.writeTxRx(port, i, 42, 6, list(payload))
                    require(status == error == 0, f"Write failed on ID {i}")
                    self.sent_goal[i - 1] = new[i - 1]
            self.close = control.close
            self.report["close_requested"] |= self.close
            if lag.max() >= MAX_LEAD:
                self.report["held_ticks"] += 1
            else:
                self.report["targets_requested"] += 1
            step += 1
            next_tick = max(now + 1 / CONTROL_HZ, clock() + 0.017)
        return "episode step limit"
