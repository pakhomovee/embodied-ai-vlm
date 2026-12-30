"""Geometric command filter for the privileged Lift expert only."""
import numpy as np

from so101.actuator.targets import JointTargets, vector


class LiftPathTargets(JointTargets):
    """Restrict an arm proposal to the current collision-aware IK segment.

    The geometry planner sets the segment on each control tick. Its direction
    comes from the current waypoint. The proposal controls how far to advance.
    The usual drive limits and label round trip still apply after projection.
    Neither the simulator nor the student's action adapter uses this filter.
    """

    def __init__(self, limits):
        super().__init__(limits.lower, limits.upper, limits.slew, limits.epsilon)
        self.reset_path()

    def reset_path(self):
        self._origin = None

    def set_path(self, previous, goal, max_step):
        """Define the segment for this tick in arm joint coordinates (degrees)."""
        self._origin = vector(previous)[:5].copy()
        self._direction = np.asarray(goal, dtype=float) - self._origin
        self._limit = min(1., max_step / max(.001, np.max(abs(self._direction))))

    def demonstration(self, requested, previous):
        """Project the requested arm target before the standard slew and joint limits."""
        if self._origin is None or not np.array_equal(self._origin, previous[:5]):
            raise ValueError("Plan a Lift path for this previous command before filtering")
        request = vector(requested)
        direction = self._direction
        squared = direction @ direction
        if squared < 1e-10:
            # A stationary waypoint (especially hold) has no allowed arm motion.
            arm = self._origin
        else:
            progress = (request[:5] - self._origin) @ direction / squared
            arm = self._origin + np.clip(progress, 0., self._limit) * direction
        return super().demonstration(np.r_[arm, request[5]], previous)
