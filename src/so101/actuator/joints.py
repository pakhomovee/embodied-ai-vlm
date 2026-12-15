"""Named SO-101 drive targets in console order and units."""
import numpy as np


class JointDrive:
    def __init__(self, arm, settings):
        self.arm = arm
        self.feedback_bias = 0.
        self.names = [*settings.joints, settings.gripper_joint]
        active = arm.get_active_joints()
        indices = {joint.name: i for i, joint in enumerate(active)}
        self.indices = [indices[name] for name in self.names]
        self.joints = [active[i] for i in self.indices]
        limits = np.array([joint.get_limits()[0] for joint in self.joints])
        self.gripper_min, self.gripper_max = limits[-1]
        self.limits = np.rad2deg(limits)
        self.limits[-1] = [0, 100]

    def read(self, *, physical=False):
        angles = self.arm.qpos[self.indices]
        state = np.rad2deg(angles)
        state[-1] = 100 * (angles[-1] - self.gripper_min) / (self.gripper_max - self.gripper_min)
        if self.feedback_bias and not physical:
            state[-1] = np.clip(state[-1] + self.feedback_bias, 0, 100)
        return state.astype(np.float32)

    def apply(self, target):
        target = np.asarray(target, dtype=np.float64)
        if target.shape != (6,) or not np.isfinite(target).all():
            raise ValueError("Expected six finite joint targets")
        applied = np.clip(target, *self.limits.T).astype(np.float32)
        angles = np.deg2rad(applied)
        angles[-1] = self.gripper_min + (self.gripper_max - self.gripper_min) * applied[-1] / 100
        for joint, angle in zip(self.joints, angles, strict=True):
            joint.set_drive_target(angle)
        return applied
