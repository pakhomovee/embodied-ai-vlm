"""Shared joint order, normalization and command limits for the right follower."""
import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def vector(value):
    value = np.asarray(value, dtype=np.float32)
    if value.shape != (len(JOINTS),) or not np.isfinite(value).all():
        raise ValueError("Expected six finite joint values")
    return value


class JointTargets:
    def __init__(self, lower, upper, slew, label_epsilon):
        self.lower, self.upper, self.slew = map(vector, (lower, upper, slew))
        self.span = self.upper - self.lower
        if np.any(self.span <= 0) or np.any(self.slew <= 0) or not 0 < label_epsilon < 0.01:
            raise ValueError("Invalid joint bounds, slew or demonstration epsilon")
        self.epsilon = label_epsilon

    def norm(self, value):
        return 2 * (vector(value) - self.lower) / self.span - 1

    def label(self, applied):
        action = self.norm(applied)
        # Permit small rounding differences between the recorder and common bounds.
        if np.any(np.abs(action) > 1 + 5e-4):
            raise ValueError(f"Demonstration target outside shared joint limits: {applied}")
        return np.clip(action, -1 + self.epsilon, 1 - self.epsilon)

    def command(self, proposal, previous):
        target = self.lower + self.span * (np.clip(vector(proposal), -1, 1) + 1) / 2
        previous = vector(previous)
        limited = np.clip(target, previous - self.slew, previous + self.slew)
        return np.clip(limited, self.lower, self.upper)

    def demonstration(self, requested, previous):
        """Issue a target whose float32 BC label decodes to exactly that command."""
        target = np.clip(vector(requested), self.lower, self.upper)
        # Clipping to the slew boundary and rounding through normalized space
        # can each move the result by a few ULPs. Resolve this BEFORE simulation.
        for _ in range(8):
            issued = self.command(self.label(target), previous)
            if np.array_equal(issued, target):
                return issued
            target = issued
        raise ValueError("Cannot represent this demonstration command with the configured adapter")

    def validate_drive(self, drive):
        limits = getattr(drive, "command_limits", drive.limits)
        if tuple(drive.names) != JOINTS or np.any(self.lower < limits[:, 0]) or np.any(
            self.upper > limits[:, 1]
        ):
            raise ValueError("Policy joint order or bounds disagree with the simulator drive")
