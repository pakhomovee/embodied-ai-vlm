"""Privileged geometry-based Lift teacher for simulation only."""
from math import acos, asin, atan2, cos, hypot, pi, sin

import numpy as np

from so101.actuator.targets import JointTargets
from so101.config import compose_run


def grasp_yaw(pose, shoulder):
    """Choose the horizontal cube normal nearest the outward radial direction."""
    axes = pose.to_transformation_matrix()[:3, :3]
    normal = axes[:, np.argmin(abs(axes[2]))]
    yaw = atan2(normal[1], normal[0])
    x, y = pose.p[:2] - shoulder[:2]
    radial = atan2(y, x)
    return radial + (yaw - radial + pi / 4) % (pi / 2) - pi / 4


def vertical_ik(shoulder, xy, yaw, height):
    """SO-101 elbow-up solution in degrees. Height is the wrist-roll origin in metres.

    Dimensions and zero-angle offsets come from the course SO101 URDF. The
    reference grasp centers the cube 18 mm along gripper_link's local x.
    """
    x, y = xy - shoulder[:2] - .018 * np.array([cos(yaw), sin(yaw)])
    radius = max(.001, hypot(x, y))
    # Lateral offset left after the shoulder and wrist joint translations.
    pan = -atan2(y, x) - asin(.0001778 / radius)
    r = radius - .0303992
    z = height + .0611 - (shoulder[2] + .0542)
    # Solve the two-link triangle in the vertical plane through the wrist.
    a, b = hypot(.11257, .028), hypot(.1349, .0052)
    theta = acos(np.clip((r*r + z*z - a*a - b*b) / (2*a*b), -1, 1))
    lift = atan2(r, z) - atan2(b*sin(theta), a + b*cos(theta)) - atan2(.028, .11257)
    elbow = theta + atan2(.028, .11257) + atan2(.0052, .1349) - pi/2
    return np.rad2deg([pan, lift, elbow, pi/2 - lift - elbow, yaw + pan + .0486795])


class LiftExpert:
    """One stateful controller per contiguous teacher rollout, including takeovers."""

    def __init__(self, targets=None):
        self.targets = targets or JointTargets(**compose_run("training").targets)
        self.reset()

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

    def _track(self, shoulder, pose):
        yaw = grasp_yaw(pose, shoulder)
        # A low hover avoids sweeping the fixed jaw through the cube when the
        # wrist hits its flex limit near the far edge. Freeze these at closure.
        self.low = vertical_ik(shoulder, pose.p[:2], yaw, .109)
        self.hover = vertical_ik(shoulder, pose.p[:2], yaw, .155)
        # Bring distant cubes inward while lifting so wrist flex stays near
        # vertical and a slipped cube lands within reach of a second attempt.
        offset = pose.p[:2] - shoulder[:2]
        carry = shoulder[:2] + offset * min(1, .215 / max(.001, np.linalg.norm(offset)))
        self.high = vertical_ik(shoulder, carry, yaw, .187)
        for goal in (self.hover, self.high):
            goal[3] = min(goal[3], 94.9)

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
