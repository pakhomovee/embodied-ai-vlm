"""Named SO-101 drive targets in console order and units."""
import numpy as np

from .ta import DEGREES_PER_TICK, jaw_range, joint_offsets_deg


class JointDrive:
    def __init__(self, arm, settings, *, side="right"):
        self.arm = arm
        self.feedback_bias = 0.
        self.names = [*settings.joints, settings.gripper_joint]
        active = arm.get_active_joints()
        indices = {joint.name: i for i, joint in enumerate(active)}
        self.indices = [indices[name] for name in self.names]
        self.joints = [active[i] for i in self.indices]
        limits = np.array([joint.get_limits()[0] for joint in self.joints])
        self.gripper_min, self.gripper_max, reachable = jaw_range(settings, side, *limits[-1])
        self.offset_deg = joint_offsets_deg(settings, side)
        self.limits = np.rad2deg(limits)
        self.limits[:5] -= self.offset_deg[:, None]
        self.limits[-1] = reachable
        # A follower command can extend past a URDF stop. The input adapter
        # checks encoder units, while apply() enforces the model's actual travel.
        self.command_limits = self.limits
        self.calibrated = "ta" in settings
        if self.calibrated:
            ticks = np.asarray(settings["ta"][side]["span_ticks"][:5], dtype=float)
            half_span = ticks * DEGREES_PER_TICK / 2
            self.command_limits = np.vstack((np.c_[-half_span, half_span], [0.0, 100.0]))

    def geometry(self, follower):
        """Planner coordinates are URDF degrees and percent of mechanical travel."""
        q = np.array(follower, dtype=np.float32)
        q[:5] += self.offset_deg
        low, high = self.limits[5]
        q[5] = (follower[5] - low) * 100 / (high - low)
        return q

    def follower(self, geometry):
        q = np.array(geometry, dtype=np.float32)
        q[:5] -= self.offset_deg
        low, high = self.limits[5]
        q[5] = low + geometry[5] * (high - low) / 100
        # Stay inside both the encoder span and the mechanical stops after
        # the float32 action label round trip.
        lo, hi = self.command_limits.T
        return np.clip(q, np.maximum(lo, self.limits[:, 0]) + .001,
                       np.minimum(hi, self.limits[:, 1]) - .001).astype(np.float32)

    def read(self, *, physical=False):
        angles = self.arm.qpos[self.indices]
        state = np.rad2deg(angles)
        state[:5] -= self.offset_deg
        state[-1] = 100 * (angles[-1] - self.gripper_min) / (self.gripper_max - self.gripper_min)
        if self.feedback_bias and not physical:
            state[-1] = np.clip(state[-1] + self.feedback_bias, 0, 100)
        return state.astype(np.float32)

    def model_angles(self, values):
        """Convert one or more follower poses into radians in named joint order."""
        values = np.asarray(values)
        angles = np.deg2rad(values)
        if self.offset_deg.any():
            angles[..., :5] = np.deg2rad(values[..., :5] + self.offset_deg)
        angles[..., 5] = self.gripper_min + (self.gripper_max - self.gripper_min) * values[..., 5] / 100
        return angles

    def apply(self, target):
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ValueError("Expected six finite joint targets")
        applied = np.clip(target, *self.limits.T).astype(np.float32)
        angles = self.model_angles(applied)
        for joint, angle in zip(self.joints, angles, strict=True):
            joint.set_drive_target(angle)
        return applied
