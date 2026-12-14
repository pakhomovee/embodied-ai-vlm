"""Archived Lift controllers for verifying earlier DAgger recordings."""
import numpy as np

from .lift import LiftExpertV2, _AlignedLiftExpert
from .path import LiftPathTargets
from so101.actuator.targets import JointTargets
from so101.config import compose_run


class LegacyLiftExpert(LiftExpertV2):
    version = 1
    carry_radius = .215
    lift_height = .187

    def reset(self, *, resume_motion=False):
        # A sampled DAgger query may already be halfway through an approach.
        # A full takeover can afford a conservative withdrawal first.
        self.resume_motion = resume_motion
        self.phase = "start"
        self.age = self.retries = self.lost = self.adjustments = 0

    def _enter(self, phase):
        self.phase, self.age = phase, 0
        if phase == "lift":
            self.lost = 0
            self.grip = 17

    def _withdraw(self, q):
        self.clear = q[:5].copy()
        self.clear[2] -= 25
        self.clear[3] += 20
        self._enter("clear")

    def _resume_approach(self, env, q):
        # Match the interpolated descent in joint space, including wrist roll.
        descent = self.low - self.hover
        fraction = np.clip((q[:5] - self.hover) @ descent / max(1e-6, descent @ descent), 0, 1)
        if q[5] > 35 and np.max(abs(q[:5] - self.hover - fraction * descent)) < 4:
            self._enter("descend")
            return
        # Above the cube we can move directly to hover. Reinitializing a
        # withdrawal on every query would teach the student to keep retreating.
        hand = next(link for link in env.jaws if link.name == "gripper_link")
        transform = hand.entity_pose.to_transformation_matrix()
        grasp_z = transform[2] @ [.018, 0, -.094, 1]
        if grasp_z >= .055:
            self._enter("approach")
        else:
            self._withdraw(q)

    def act(self, env, previous):
        """Call once before each step with the last issued target, initially measured q."""
        drive = env.drives["right"]
        q = drive.read()
        grasped = env.grasp(env.contacts())[1]
        if self.phase in ("start", "approach", "descend"):
            shoulder = drive.arm.links[1].entity_pose.p.astype(float)
            self._track(shoulder, env.cubes["red"].pose)
        if self.phase == "start":
            self.targets.validate_drive(drive)
            if grasped:
                if env.bounds()[0][2] >= .055:
                    self.high = q[:5].copy()
                self._enter("lift")
            elif np.max(abs(q[:5] - self.low)) < 1.6:
                self._enter("close")
            elif self.resume_motion:
                self._resume_approach(env, q)
            elif np.max(abs(q[:5] - self.hover)) < 5:
                self._enter("approach")
            else:
                self._withdraw(q)

        self.age += 1
        speed = 2.5
        opening = 46
        if self.phase == "clear":
            goal = self.clear
            opening = 23 if q[1] < -65 else 46
            if self.age >= 15:
                self._enter("approach")
        elif self.phase in ("approach", "descend"):
            descending = self.phase == "descend"
            goal = self.low if descending else self.hover
            speed = 1.25 if descending else 2.5
            # A fast pass through the target is not a settled approach.
            velocity = drive.arm.qvel[drive.indices[:5]]
            if np.max(abs(q[:5] - goal)) < 1.6 and np.max(abs(velocity)) < 1:
                self._enter("close" if descending else "descend")
            elif self.age > (45 if descending else 85):
                self.retries += 1
                self._withdraw(q)
        elif self.phase == "close":
            goal = self.low
            opening = 17
            if grasped and self.age >= 12:
                self._enter("lift")
            elif self.age > 25:
                self.retries += 1
                self._enter("approach")
        else:
            goal = self.high
            # If the cube keeps rotating after settling, ease pressure relative
            # to the measured aperture. Leave a stable grasp undisturbed.
            if self.phase == "hold" and self.age % 30 == 0 and env.hold_motion[1] > .24:
                self.grip = max(12, q[5] - 4)
                self.adjustments += 1
            opening = self.grip
            speed = 1.15
            self.lost = 0 if grasped else self.lost + 1
            if self.lost > 5:
                self.retries += 1
                self._enter("approach")
            elif self.phase == "lift" and np.max(abs(previous[:5] - goal)) < .01:
                self._enter("hold")

        # Synchronize the arm axes, then enforce the same per-joint slew,
        # bounds and float32 label round trip as the student demonstrations.
        delta = goal - previous[:5]
        command = previous[:5] + delta * min(1, speed / max(.001, np.max(abs(delta))))
        return self.targets.demonstration(np.r_[command, opening], previous)


class LiftExpertV3(_AlignedLiftExpert):
    """Archived v3 adapter, for reproducing the original commands only."""

    version = 3

    def __init__(self, targets=None):
        limits = targets if targets is not None else JointTargets(**compose_run("training").targets)
        super().__init__(LiftPathTargets(limits))

    def reset(self, *, resume_motion=False):
        super().reset(resume_motion=resume_motion)
        self.targets.reset_path()

    def act(self, env, previous):
        goal, opening, speed = self._plan(env, previous)
        self.targets.set_path(previous, goal, speed)
        return self.targets.demonstration(np.r_[goal, opening], previous)
