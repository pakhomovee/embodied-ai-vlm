"""SO-101 gripper targets in percentage points of joint travel."""


class LiftGripper:
    """Turn open/close intent into a rate-limited target with jaw feedback."""

    open_pct = 46.0
    closed_pct = 17.0
    close_step = 4.0
    feedback_period = 3  # 100 ms at the Lift control rate of 30 Hz.

    def target(self, previous, measured, *, close, carrying, step):
        if not close:
            return min(self.open_pct, previous + 10.0)
        if not carrying:
            return max(self.closed_pct, previous - self.close_step)
        # Use the environment clock so independent DAgger branches agree.
        if step % self.feedback_period == 0:
            return min(previous + 1.5, max(12.0, measured - 4.0))
        return previous


class BinaryGripper:
    """Decode a single CLOSE bit from jaw readings and the 30 Hz command clock.

    All openings are percentages of calibrated jaw travel. No hidden state,
    task identifier, simulator contact, object pose or action phase is needed.
    """

    open_pct = 46.0
    closed_pct = 17.0
    max_hold_pct = 24.0
    feedback_period = 3

    def building_pressure(self, previous):
        # Leave room for float32 rounding of normalized command labels.
        return previous > self.max_hold_pct + 0.05

    def target(self, previous, measured, *, close, step):
        if not close:
            return min(self.open_pct, previous + 10.0)
        if self.building_pressure(previous):
            # Approach gently, then seat the jaws before entering regulation.
            # From 46%, this gives 43, 40, ..., 28, 25, 17.
            if previous > self.closed_pct + 10.0:
                return previous - 3.0
            return self.closed_pct
        if step % self.feedback_period == 0:
            return max(
                self.closed_pct, min(self.max_hold_pct, previous + 1.5, measured - 4.0)
            )
        return max(self.closed_pct, min(self.max_hold_pct, previous))


class CalibratedGripper(BinaryGripper):
    """Binary TA control in mechanical travel units, before follower conversion."""

    open_pct = 48.0
    closed_pct = 10.0

    def target(self, previous, measured, *, close, step):
        # High TA damping slows the actual finger. Maintain pressure even when
        # the moving finger touches first and its measured travel stops changing.
        if close:
            return max(self.closed_pct, previous - 10.0)
        return min(self.open_pct, previous + 10.0)

    def follower_target(self, drive, previous, measured, *, close, step):
        low, high = drive.limits[5]
        scale = (high - low) / 100
        opening = self.target((previous - low) / scale, (measured - low) / scale,
                              close=close, step=step)
        return low + opening * scale
