"""Privileged geometry-based Lift teacher for simulation only."""
from math import acos, asin, atan2, cos, hypot, pi, sin

import numpy as np

from so101.actuator.gripper import BinaryGripper, LiftGripper
from so101.actuator.targets import JointTargets
from so101.config import compose_run
from .pickup import capture, descent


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


class LiftExpertV2:
    """Closed-loop Lift teacher. Only the simulator and previous command drive control."""

    version = 2
    carry_radius = .205
    lift_height = .195

    def __init__(self, targets=None):
        self.targets = targets or JointTargets(**compose_run("training").targets)
        self.reset()

    def reset(self, *, resume_motion=False):
        """Clear diagnostics. Both entry modes now infer motion from the live state."""
        self.phase = "start"
        self.retries = self.adjustments = 0

    def _yaw(self, pose, shoulder, previous):
        return grasp_yaw(pose, shoulder)

    def _track(self, shoulder, pose, previous=None):
        yaw = self._yaw(pose, shoulder, previous)
        # A low hover avoids sweeping the fixed jaw through the cube when the
        # wrist hits its flex limit near the far edge.
        self.low = vertical_ik(shoulder, pose.p[:2], yaw, .109)
        self.hover = vertical_ik(shoulder, pose.p[:2], yaw, .155)
        # Bring distant cubes inward while lifting so wrist flex stays near
        # vertical and a slipped cube lands within reach of a second attempt.
        offset = pose.p[:2] - shoulder[:2]
        carry = shoulder[:2] + offset * min(1, self.carry_radius / max(.001, np.linalg.norm(offset)))
        self.high = vertical_ik(shoulder, carry, yaw, self.lift_height)
        for goal in (self.hover, self.high):
            goal[3] = min(goal[3], 94.9)

    def _approach(self, env, q, previous):
        return self._approach_path(env, q, previous, closing_tolerance=1.6, descent_tolerance=4,
                                   descent_speed=1.25)

    def _approach_path(self, env, q, previous, *, closing_tolerance, descent_tolerance, descent_speed):
        # Enter closure from the live pose. A nearly shut, empty hand needs
        # clearance to reopen before another attempt.
        closing = 17.05 < previous[5] < 44
        if np.max(abs(q[:5] - self.low)) < (closing_tolerance if closing else 1.6) and q[5] > 20:
            return "close", self.low, max(17, previous[5] - 4), 2.5

        # A hand already on the descent path can continue at any point on it.
        descent = self.low - self.hover
        fraction = np.clip((q[:5] - self.hover) @ descent / max(1e-6, descent @ descent), 0, 1)
        tolerance = min(descent_tolerance, 4 + 10 * fraction)
        if q[5] > 35 and np.max(abs(q[:5] - self.hover - fraction * descent)) < tolerance:
            return "descend", self.low, 46, descent_speed

        hand = next(link for link in env.jaws if link.name == "gripper_link")
        grasp_z = hand.entity_pose.to_transformation_matrix()[2] @ [.018, 0, -.094, 1]
        if grasp_z < .055:
            # Raise the hand incrementally until it clears the cube. A restart
            # must not create a new relative waypoint or restart a fixed timer.
            return "clear", previous[:5] + [0, 0, -2.5, 2, 0], 23 if q[1] < -65 else 46, 2.5
        return "approach", self.hover, 46, 2.5

    def _pressure(self, previous, measured):
        return max(12, measured - 4)

    def _plan(self, env, previous):
        drive = env.drives["right"]
        if self.phase == "start":
            self.targets.validate_drive(drive)
        q = drive.read()
        grasped = env.grasp(env.contacts())[1]
        phase, goal, opening, speed = self._motion(env, previous, drive, q, grasped)
        # Phase records the command issued on this tick. It never selects a goal.
        if self.phase in ("close", "lift", "hold") and phase in ("clear", "approach", "descend"):
            self.retries += 1
        self.phase = phase
        return goal, opening, speed

    def _motion(self, env, previous, drive, q, grasped):
        # Aim for a centimetre of margin. A settling cube can sag a few mm
        # while the arm stops. Avoid restarting the lift when it is still clear.
        height = env.bounds()[0][2] if grasped else 0.
        clearance = height - env.config.height_m
        if clearance >= .010 or (clearance >= .001 and env.hold_motion[0] < .025):
            # The previous target survives an independent branch replay. Tracking
            # measured q here would integrate the servo error on every replan.
            phase, goal, speed = "hold", previous[:5], 1.15
            opening = np.clip(previous[5], 12, max(12, q[5] - 3))
            # Synchronize pressure corrections to the simulation clock, not the
            # age of a particular controller instance.
            if env.hold_motion[1] > .24 and env.steps % 15 == 0:
                opening = self._pressure(previous[5], q[5])
                self.adjustments += 1
        else:
            shoulder = drive.arm.links[1].entity_pose.p.astype(float)
            self._track(shoulder, env.cubes["red"].pose, previous)
            if grasped and previous[5] > 17.05 and height < .01:
                # Finish building grip pressure before lifting. The last issued
                # opening provides the progress signal even on a fresh branch.
                phase, goal, opening, speed = "close", previous[:5], max(17, previous[5] - 4), 2.5
            elif grasped:
                phase, goal, opening, speed = "lift", self.high, 17, 1.15
            else:
                phase, goal, opening, speed = self._approach(env, q, previous)

        return phase, goal, opening, speed

    def act(self, env, previous):
        """Compute one absolute target from the current state and last applied command."""
        goal, opening, speed = self._plan(env, previous)
        delta = goal - previous[:5]
        command = previous[:5] + delta * min(1, speed / max(.001, np.max(abs(delta))))
        return self.targets.demonstration(np.r_[command, opening], previous)


class _AlignedLiftExpert(LiftExpertV2):
    def _yaw(self, pose, shoulder, previous):
        # At a diagonal, tiny contact-induced rotations can swap equivalent
        # cube faces. Keep the aligned face while closing and carrying. Use
        # the last command so independent DAgger replays make the same choice.
        yaw = grasp_yaw(pose, shoulder)
        if previous is not None and previous[5] < 45:
            aligned = np.deg2rad(previous[4] - previous[0]) - .0486795
            error = (aligned - yaw + pi) % (2*pi) - pi
            if abs(abs(error) - pi/2) < np.deg2rad(10):
                return yaw + np.sign(error) * pi/2
        return yaw

    def _pressure(self, previous, measured):
        # Ease pressure gradually. Releasing too quickly can let a rotating
        # cube slide down the jaws before it has settled.
        return min(previous + 1.5, super()._pressure(previous, measured))


class LiftExpertV4(_AlignedLiftExpert):
    """Causal Lift controller. All corrections are computed before issuing a target."""

    version = 4

    def _carry_goal(self):
        # Carry above the shoulder to shorten the lever arm of pan errors.
        return np.array([0., self.targets.lower[1], -12., self.targets.upper[3], 0.])

    def _approach(self, env, q, previous):
        # Enter descent and closure with the original tight alignment gates.
        # Once partway down or closing, correct small errors in place instead
        # of pulling out. Larger misses still trigger a physical retry.
        return self._approach_path(env, q, previous, closing_tolerance=5, descent_tolerance=8,
                                   descent_speed=1.75)

    def _motion(self, env, previous, drive, q, grasped):
        if not grasped:
            shoulder = drive.arm.links[1].entity_pose.p.astype(float)
            self._track(shoulder, env.cubes["red"].pose, previous)
            return self._approach(env, q, previous)

        height = env.bounds()[0][2]
        if previous[5] > 17.05 and height < .01:
            return "close", previous[:5], max(17, previous[5] - 4), 2.5

        phase, goal = self._carry(previous, q, height, env.config.height_m)
        clearance = height - env.config.height_m
        opening = 17
        if clearance >= .010 or (clearance >= .001 and env.hold_motion[0] < .025):
            opening = np.clip(previous[5], 12, max(12, q[5] - 3))
            if env.hold_motion[1] > .24 and env.steps % 15 == 0:
                opening = self._pressure(previous[5], q[5])
                self.adjustments += 1
        return phase, goal, opening, 2.4

    def _carry(self, previous, q, height, threshold):
        # Return toward a fixed reference each tick so a disturbance does not
        # become the reference for the rest of the hold.
        goal = self._carry_goal()
        clearance = height - threshold
        holding = (clearance > .005 and np.max(abs(previous[:5] - goal)) < 4
                   and np.max(abs(q[:5] - goal)) < 12)
        if holding:
            # Allow some elbow compliance to avoid jerking the cube back after
            # a small displacement. The measured loaded elbow settles about
            # 0.6 degrees above its target on the simulated arm.
            goal[2] += np.clip(.5 * (q[2] - goal[2] - .6), -.9, .9)
        return ("hold" if holding else "lift"), goal


class LiftExpertV5(LiftExpertV4):
    """V5 coordinates lift clearance with measured-jaw feedback."""

    version = 5
    gripper = LiftGripper()
    binary_gripper = None
    close_phases = ("close", "lift", "hold")
    pickup_clearance_m = .010

    def _motion(self, env, previous, drive, q, grasped):
        carrying = False
        if not grasped:
            shoulder = drive.arm.links[1].entity_pose.p.astype(float)
            self._track(shoulder, env.cubes["red"].pose, previous)
            phase, goal, _, speed = self._approach(env, q, previous)
        else:
            height = env.bounds()[0][2]
            # The binary decoder reserves a band of targets for pressure
            # regulation. Easing within that band must not restart closure.
            if self.binary_gripper:
                building = self.binary_gripper.building_pressure(previous[5])
            else:
                carrying = height >= self.pickup_clearance_m
                building = not carrying and previous[5] > self.gripper.closed_pct + .05
            if building:
                phase, goal, speed = "close", previous[:5], 2.5
            else:
                phase, goal = self._carry(previous, q, height, env.config.height_m)
                speed = 2.4
        close = phase in self.close_phases
        if self.binary_gripper:
            opening = self.binary_gripper.target(previous[5], q[5], close=close, step=env.steps)
        else:
            opening = self.gripper.target(previous[5], q[5], close=close, carrying=carrying, step=env.steps)
        regulating = (close and not self.binary_gripper.building_pressure(previous[5])
                      if self.binary_gripper else carrying)
        if regulating and abs(opening - previous[5]) > .001:
            self.adjustments += 1
        return phase, goal, opening, speed


class LiftExpert(LiftExpertV5):
    """V6 uses finger-frame pickup geometry and feedback around a fixed hold pose."""

    version = 6

    def __init__(self, targets=None, *, binary_gripper=False):
        super().__init__(targets)
        self.binary_gripper = BinaryGripper() if binary_gripper else None

    @property
    def close_intents(self):
        return {"right": self.phase in self.close_phases}

    def _approach(self, env, q, previous):
        hand = next(link for link in env.jaws if link.name == "gripper_link")
        transform = hand.entity_pose.to_transformation_matrix()
        local = transform[:3, :3].T @ (env.cubes["red"].pose.p - transform[:3, 3])
        error = np.max(abs(q[:5] - self.low))
        if capture(local, error, q[5], previous[5]):
            return "close", self.low, 17, 2.5
        waypoint = descent(q, previous, self.hover, self.low, local)
        if waypoint is not None:
            return "descend", waypoint, 46, 2.65
        if transform[2] @ [.018, 0, -.094, 1] < .055:
            return "clear", previous[:5] + [0, 0, -2.5, 2, 0], 46, 2.5
        return "approach", self.hover, 46, 2.8

    def _carry(self, previous, q, height, threshold):
        goal = self._carry_goal()
        if (height < threshold + .005 or np.max(abs(previous[:5] - goal)) >= 4
                or np.max(abs(q[:5] - goal)) >= 12):
            return "lift", goal
        # The loaded elbow settles ~0.6 degrees above target. Oppose
        # deflections around that equilibrium while leaving the other axes fixed.
        goal[2] -= np.clip(2 * (q[2] - goal[2] - .6), -1.8, 1.8)
        return "hold", goal
