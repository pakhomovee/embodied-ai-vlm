"""Privileged pick-and-place controllers for the SO-101 Stack and Sort simulators."""

from math import acos, asin, atan2, cos, hypot, pi, sin

import numpy as np

from so101.actuator.gripper import BinaryGripper, CalibratedGripper, LiftGripper
from so101.actuator.targets import JointTargets, vector
from so101.config import compose_run

from .lift import grasp_yaw
from .pickup import ROBUST, capture, descent, grip_ready, refined_setup

PHASES = (
    "park",
    "approach",
    "descend",
    "close",
    "raise",
    "carry",
    "lower",
    "release",
    "retreat",
    "done",
)
WRIST_ROLL_OFFSET = 0.0486795


def finger_ik(shoulder, center, yaw, local, tilt=0.0):
    """Solve the SO-101 elbow-up pose for an offset point in the hand frame.

    Distances are in metres, yaw and forward tilt in radians. Return joint
    targets in degrees and the unclipped cosine for checking reach. The link
    lengths and frame offsets follow the same URDF as Lift's vertical_ik.
    """
    x, y = center[:2] - shoulder[:2]
    radial = atan2(y, x)
    pan = -radial
    ct, st = cos(tilt), sin(tilt)
    # The lateral offset rotates with wrist roll, which itself depends on pan.
    for _ in range(4):
        roll = yaw + pan
        u = local[0] * cos(roll) - local[1] * sin(roll)
        v = local[0] * sin(roll) + local[1] * cos(roll)
        pan = -radial + asin(
            np.clip((v - 0.0001778) / max(0.001, hypot(x, y)), -0.999, 0.999)
        )
    depth = 0.0611 - local[2]
    r = x * cos(pan) - y * sin(pan) - 0.0303992 - u * ct - depth * st
    z = center[2] - shoulder[2] - 0.0542 - u * st + depth * ct
    a, b = hypot(0.11257, 0.028), hypot(0.1349, 0.0052)
    c = (r * r + z * z - a * a - b * b) / (2 * a * b)
    theta = acos(np.clip(c, -1, 1))
    lift = (
        atan2(r, z) - atan2(b * sin(theta), a + b * cos(theta)) - atan2(0.028, 0.11257)
    )
    elbow = theta + atan2(0.028, 0.11257) + atan2(0.0052, 0.1349) - pi / 2
    q = np.rad2deg(
        [pan, lift, elbow, pi / 2 - tilt - lift - elbow, yaw + pan + WRIST_ROLL_OFFSET]
    )
    return q, c


def solve(shoulder, center, yaw, local, wrist_limit=94):
    # Approach the outer edge at an angle to keep wrist flex within its range.
    for deg in range(0, 42, 2):
        goal, reach = finger_ik(shoulder, center, yaw, local, np.deg2rad(deg))
        if reach < 0.995 and goal[3] < wrist_limit:
            break
    return goal


class PickPlace:
    """Control one arm from the live scene. Phase is a diagnostic only."""

    gripper = LiftGripper()
    pickup_clearance_m = 0.010
    # One +10 point command from a carrying target always crosses this threshold.
    release_threshold = 25.0

    def __init__(self, env, side, role, targets, binary_gripper=None):
        self.binary_gripper = binary_gripper
        self.side, self.role, self.targets = side, role, targets
        self.stack = env.task == "stack"
        self.drive = env.drives[side]
        if self.drive.calibrated:
            self.binary_gripper = CalibratedGripper()
            limits = getattr(env, "domain", {}).get("wrist_limit_deg", {})
            self.flex_limit = min(94., limits.get(side, 94.99) + self.drive.offset_deg[3] - 1.)
        else:
            self.flex_limit = 94.
            self.targets.validate_drive(self.drive)
        self.shoulder = self.drive.arm.links[1].entity_pose.p.astype(float)
        self.hand = next(
            link for link in env.jaws_by_arm[side] if link.name == "gripper_link"
        )
        self.phase = "park"
        self.park = np.array([0.0, -74.0, 50.0, 86.0, 0.0])
        self.home = np.array([0.0, -80.0, 42.0, 85.0, 0.0])

    def overhead(self, pos, yaw, local, *, carrying=False):
        """Use a lower waypoint if a full 55 mm approach hits a joint limit."""
        heights = (0.055, 0.035, 0.022) if carrying else (0.055, 0.040, 0.025, 0.015)
        for height in heights:
            goal = solve(self.shoulder, pos + [0, 0, height], yaw, local, self.flex_limit)
            if not self.stack or (
                np.all(self.targets.lower[:5] <= goal)
                and np.all(goal <= self.targets.upper[:5])
            ):
                break
        return goal

    def pick(self, env, q, previous, local):
        cube = env.cubes[self.role]
        p = cube.pose.p.astype(float)
        yaw = grasp_yaw(cube.pose, self.shoulder)
        other = env.cubes["green" if self.role == "red" else "red"].pose.p
        direction = np.array([cos(yaw), sin(yaw)])
        gap = other[:2] - p[:2]
        along, lateral = gap @ direction, gap @ [-direction[1], direction[0]]
        # If the open finger would sweep through the neighbor, pinch across
        # the other pair of cube faces.
        if (
            other[2] < 0.04
            and p[2] < 0.04
            and (-0.053 if self.stack else -0.046) < along < 0.079
            and abs(lateral) < 0.032
        ):
            radial = atan2(p[1] - self.shoulder[1], p[0] - self.shoulder[0])
            yaw += pi / 2 if yaw < radial else -pi / 2
        # After a drop close to the base, the elbow can be blocked even
        # with a valid IK solution. Try other face pairs from above. Use the
        # simulator clock so replaying from a DAgger boundary picks the same yaw.
        retry = self.stack and np.linalg.norm(p[:2] - self.shoulder[:2]) < 0.135
        base_retry = (retry and ROBUST and refined_setup(env)
                      and env.steps >= 10 * env.config.control_hz)
        if retry and env.steps >= 8 * env.config.control_hz:
            yaw = grasp_yaw(cube.pose, self.shoulder)
            turn = (env.steps // (8 * env.config.control_hz)) % 3
            yaw += (0, pi / 2, -pi / 2)[turn]
        # Clamp the yaw choice to the already aligned pair of faces near
        # contact. A tiny rotation at a diagonal can otherwise swap faces.
        if (self.stack and p[2] > 0.036) or np.linalg.norm(
            local - [0.018, 0, -0.091]
        ) < (0.038 if self.stack else 0.060):
            aligned = np.deg2rad(q[4] - q[0]) - WRIST_ROLL_OFFSET
            yaw += round((aligned - yaw) / (pi / 2)) * (pi / 2)
        grasp = np.array([0.018, 0.0, -0.091])
        if self.drive.calibrated:
            # A slanted approach can trap one pad against the tabletop. Cycle
            # through a shallower grasp and extra fixed-finger clearance using
            # the episode clock. This also covers retries from student states.
            variant = (env.steps // (5 * env.config.control_hz)) % 3
            grasp[0], grasp[2] = ((.013, -.091), (.020, -.097), (.017, -.094))[variant]
            # Withdraw and change the pair of faces after a blocked approach.
            # Derive the retry from the simulator clock, even on a fresh query.
            if env.steps >= 10 * env.config.control_hz:
                cycle, tick = divmod(env.steps, 5 * env.config.control_hz)
                if tick < env.config.control_hz:
                    return "approach", self.home, 2.8
                yaw = grasp_yaw(cube.pose, self.shoulder)
                yaw += (0, pi / 2, -pi / 2)[(cycle - 1) % 3]
                if base_retry and cycle % 3 == 1:
                    # Between the cube and the base there may be no room for
                    # the fixed finger. Put it on the far face if roll permits.
                    reverse = yaw + pi
                    roll = solve(self.shoulder, p, reverse, grasp, self.flex_limit)[4]
                    if roll > 180:
                        reverse -= 2 * pi
                        roll -= 360
                    if self.targets.lower[4] < roll - self.drive.offset_deg[4] < self.targets.upper[4]:
                        yaw = reverse
        low = solve(self.shoulder, p, yaw, grasp, self.flex_limit)
        # A retry can approach the same pair of faces from the opposite
        # direction. Avoid a half-turn of the wrist after a failed release.
        turn = previous[4] - low[4]
        if abs(turn) > 120 and not base_retry:
            alternate = yaw + np.sign(turn) * pi
            other_low = solve(self.shoulder, p, alternate, grasp, self.flex_limit)
            if self.targets.lower[4] < other_low[4] < self.targets.upper[4] and abs(
                other_low[4] - previous[4]
            ) < abs(turn):
                yaw, low = alternate, other_low
        hover = self.overhead(p, yaw, grasp)
        error = np.max(abs(low - q[:5]))
        # A tilted pickup can seat the cube slightly farther across the jaw.
        # For a shallow Sort grasp the wrist may stop short even after
        # reaching the requested target. Allow 3 mm more depth in that case.
        at_target = (
            not self.stack
            and 0.011 < local[0] < 0.026
            and np.max(abs(previous[:5] - low)) < 1
        )
        near = (
            (0.026 <= local[0] < 0.029 or at_target)
            and abs(local[1]) < 0.008
            and (-0.100 if self.stack else -0.105) < local[2] < -0.084
        )
        if self.drive.calibrated:
            # Two cubes squeezed together can move as a unit even though
            # neither has a two-pad grasp. Back out before dragging both.
            if (ROBUST and refined_setup(env) and q[5] > 37 and previous[5] < 30
                    and np.linalg.norm(other - p) < .039):
                neighbor = self.grasp_offset(env.cubes["green" if self.role == "red" else "red"])
                if (.025 < neighbor[0] < .055 and abs(neighbor[1]) < .020
                        and -.115 < neighbor[2] < -.075):
                    return "approach", hover, 2.8
            if grip_ready(local, q[5], previous[5], refined=refined_setup(env)):
                # Counter the displacement caused by the moving finger.
                # The pinched cube center sits 7 mm from the fixed jaw origin.
                if previous[5] < 24 and q[5] < 35:
                    low = solve(self.shoulder, p, yaw, [.005, 0., grasp[2]], self.flex_limit)
                return "close", low, 1.8
        elif capture(local, error, q[5], previous[5]) or (
            near and error < 3.5 and q[5] > 20 and previous[5] > 17.05
        ):
            return "close", low if error < 5 else previous[:5], 1.8
        # Unload a blocked downward grasp on Stack. Sort also has shallow,
        # angled approaches where a similar offset is normal during descent.
        if self.stack and local[0] < 0.009 and -0.129 < local[2] < -0.111 and error > 5:
            return "approach", q[:5] + [0, 0, -7, 5, 0], 3.0
        waypoint = descent(q, previous, hover, low, local, refined=refined_setup(env))
        if waypoint is not None:
            return "descend", waypoint, 2.65
        # On long reaches a slew-limited elbow can trail the shoulder.
        # Keep the hand high until it catches up, or the open jaw can
        # sweep the cube out of reach before descent even starts.
        if not self.stack and low[2] < -45 and previous[2] > hover[2] + 3:
            hover[1] -= 0.6 * (previous[2] - hover[2] - 3)
        return "approach", hover, 2.8

    def destination(self, env):
        if self.stack:
            return env.cubes["green"].pose.p.astype(float) + [0.0, 0.0, 0.030]
        xy = np.mean(env.zones[env.destinations[self.role]], axis=0)
        return np.r_[xy, 0.015]

    def grasp_offset(self, cube):
        transform = self.hand.entity_pose.to_transformation_matrix()
        return transform[:3, :3].T @ (cube.pose.p - transform[:3, 3])

    def stack_ready(self, env, cube, pos, place, supported):
        """Allow an off-center landing if motion leaves room on the green face."""
        green = env.cubes["green"]
        # First allow the normal descent to align the cubes. On a long
        # attempt, also accept a short drop with extra room for landing.
        late = env.steps >= 5 * env.config.control_hz
        refined = refined_setup(env)
        if not supported and not ((late or refined) and -0.002 < pos[2] - place[2] < 0.010):
            return False
        # Check the red center now and two intervals into opening. Queued
        # commands still move the arm before the fingers start to open.
        # Resolve horizontal distances along the green cube's own face edges.
        axes = green.pose.to_transformation_matrix()[:3, :3]
        plane = axes[:2, np.argsort(abs(axes[2]))[:2]]
        xy = (pos[:2] - place[:2]) @ plane
        velocity = (
            cube.body.linear_velocity[:2] - green.body.linear_velocity[:2]
        ) @ plane
        delay = getattr(env, "domain", {}).get("latency", 0) if refined and ROBUST else 0
        # The lower controller brakes during the queue, so estimate the
        # displacement under linear deceleration to zero lateral speed.
        projected = xy + ((2 + .5 * delay) / env.config.control_hz) * velocity
        extent = max(np.max(abs(xy)), np.max(abs(projected)))
        # A slow, supported landing needs no further centering. For a moving
        # cube keep at least 3 mm to the edge, or 7 mm if still airborne.
        if supported and all(
            np.linalg.norm(c.body.linear_velocity) <= env.config.stable_linear_m_s
            and np.linalg.norm(c.body.angular_velocity)
            <= env.config.stable_angular_rad_s
            for c in (cube, green)
        ):
            return extent < 0.015
        if refined and ROBUST:
            # Accept a slow off-center landing or one moving back toward
            # the face center. Keep 5 mm of projected support in free fall.
            return (np.max(abs(xy)) < (.014 if supported else .012)
                    and np.max(abs(projected)) < (.013 if supported else .010)
                    and np.linalg.norm(velocity) < .15
                    and np.linalg.norm(cube.body.linear_velocity) < .18)
        return (
            extent < (0.012 if supported else 0.008)
            and np.linalg.norm(velocity) < (0.15 if late else 0.05)
            and np.linalg.norm(cube.body.linear_velocity) < (0.18 if late else 0.05)
        )

    def plan(self, env, previous, go, q, elevated):
        cube = env.cubes[self.role]
        pos = cube.pose.p.astype(float)
        place = self.destination(env)
        dist = np.linalg.norm(pos[:2] - place[:2])
        contacts = list(env.contacts(cube))
        held = env.grasp(contacts, self.side)[1]
        local = self.grasp_offset(cube)
        yaw = np.deg2rad(q[4] - q[0]) - WRIST_ROLL_OFFSET
        # The startup clearance interval belongs to the simulator clock.
        # Reconstructing this object never restarts that interval.
        if (not go or env.steps < 9) and not held:
            if not go:
                # Align pan and roll while the first arm clears the shared area.
                # Keep the shoulder and elbow tucked away until it is safe.
                # By pickup time the neighboring cube will be out of the way.
                goal = solve(
                    self.shoulder,
                    pos,
                    grasp_yaw(cube.pose, self.shoulder),
                    [0.018, 0, -0.091],
                )
                self.park[[0, 4]] = goal[[0, 4]]
            return "park", self.park, 2.8
        above = pos[2] > place[2] - 0.009
        close_to_place = dist < (0.024 if self.stack else 0.045) and above
        opening = previous[5] > self.release_threshold
        if self.stack:
            green = env.cubes["green"]
            placed = above and env.supports(contacts, green.body, green)
            # Keep the hand clear during brief losses of contact as red rocks
            # flat. A fall below the top returns to pickup on the next command.
            clear = not held and (placed or close_to_place)
            release = clear or (opening and close_to_place)
            can_retreat = True
            if (
                held
                and close_to_place
                and not opening
                and self.stack_ready(env, cube, pos, place, placed)
            ):
                # Unload the fingers before moving away from a supported cube.
                return "release", q[:5], 2.8
        else:
            status = env.placement(self.role, contacts)
            placed = status["placed"]
            if held and status["inside"] and refined_setup(env) and pos[2] < (.040 if ROBUST else .031):
                # Accept any landing with room for drift during the jaw opening.
                low, high = cube.bounds()
                shift = cube.body.linear_velocity[:2] * (3 / env.config.control_hz)
                margin = .002 if ROBUST else .004
                if env.in_destination(self.role, low[:2] + shift - margin, high[:2] + shift + margin):
                    return "release", q[:5], 2.8
            # Withdraw while a released cube settles. Reassess the live
            # placement every command in case it leaves the zone again.
            clear = status["inside"] and not held
            release = close_to_place and (opening or not held)
            can_retreat = status["inside"] or previous[5] > 46.5
        if release:
            if previous[5] < 45:
                target = pos.copy()
                target[2] = max(target[2], place[2] + 0.006)
                retreat = solve(self.shoulder, target, yaw, local + [0.003, 0, 0])
                return "release", retreat, 2.8
            if can_retreat and np.linalg.norm(local - [0.018, 0, -0.091]) < 0.033:
                return (
                    "retreat",
                    solve(self.shoulder, pos + [0, 0, 0.05], yaw, [0.025, 0, -0.091]),
                    2.8,
                )
        if clear:
            if not self.stack and not placed:
                return "retreat", self.home, 2.8
            return "done", self.home, 2.8
        if not held:
            return self.pick(env, q, previous, local)
        # During transport a larger jaw target can mean pressure regulation.
        # Finish closing only at the pickup, before the first cm of clearance.
        building = (
            self.binary_gripper.building_pressure(previous[5])
            if self.binary_gripper
            else not elevated and previous[5] > self.gripper.closed_pct + 0.05
        )
        if building and not close_to_place:
            return "close", previous[:5], 1.8
        if dist > (0.021 if self.stack else 0.043):
            if pos[2] < 0.060 and (
                self.stack
                or self.role not in env.carried[self.side]
                or (dist > 0.095 and pos[2] < 0.047)
            ):
                target = pos.copy()
                target[2] = 0.082
                target[:2] += 0.004 * (place[:2] - pos[:2]) / dist
                return "raise", solve(self.shoulder, target, yaw, local), 2.2
            x, y = place[:2] - self.shoulder[:2]
            drop = atan2(y, x) + np.deg2rad(q[4]) - WRIST_ROLL_OFFSET
            return (
                "carry",
                self.overhead(place, drop, local, carrying=True),
                2.2,
            )
        return self.lower(cube, place, yaw, local, q, dist)

    def lower(self, cube, place, yaw, local, q, dist):
        target = place + [0, 0, 0.006]
        if self.stack:
            # A tilted cube rocks flat on release. Aim the lower face at green.
            axes = cube.pose.to_transformation_matrix()[:3, :3]
            normal = axes[:, np.argmax(abs(axes[2]))]
            target[:2] += 0.015 * np.sign(normal[2]) * normal[:2] + 0.0006 * np.array(
                [cos(yaw), sin(yaw)]
            )
            # Clear the supporting cube while correcting a sideways miss.
            if dist > 0.010:
                target[2] += min(0.014, (dist - 0.010) * 1.3)
        # Leave room for correction near the wrist flex limit.
        goal = solve(self.shoulder, target, yaw, local, min(self.flex_limit, 91) if self.stack else self.flex_limit)
        pos = cube.pose.p.astype(float)
        err = pos - target
        if self.stack:
            speed = np.linalg.norm(cube.body.linear_velocity[:2])
            ready = (
                np.linalg.norm(err[:2]) < 0.0024
                and abs(err[2]) < 0.0035
                and speed < 0.19
            )
        else:
            ready = dist < 0.020 and pos[2] < 0.031
        if ready:
            return "release", goal, 2.8
        # Proportional feedback replaces the session-dependent error integral.
        return "lower", goal + np.clip(2.2 * (goal - q[:5]), -4.0, 4.0), 1.6

    def act(self, env, previous, go):
        follower = previous
        q = self.drive.read()
        if self.drive.calibrated:
            previous = self.drive.geometry(previous)
            q = self.drive.geometry(q)
        elevated = (
            not self.binary_gripper
            and env.cubes[self.role].bounds()[0][2] >= self.pickup_clearance_m
        )
        self.phase, goal, speed = self.plan(env, previous, go, q, elevated)
        # Keep a parked hand compact in the shared workspace. There is no
        # third jaw setting for parking or for releasing in binary mode.
        self.close_intent = self.phase in ("park", "close", "raise", "carry", "lower")
        if self.binary_gripper:
            opening = self.binary_gripper.target(
                previous[5], q[5], close=self.close_intent, step=env.steps
            )
        elif self.phase == "park":
            opening = 24.0
        elif self.phase in ("release", "retreat", "done"):
            opening = 55.0
        else:
            carrying = self.phase in ("raise", "carry", "lower")
            opening = self.gripper.target(
                previous[5],
                q[5],
                close=carrying or self.phase == "close",
                carrying=carrying and elevated,
                step=env.steps,
            )
            if carrying:
                # Keep feedback distinct from an intentional opening across
                # restarts, even while lowering into the destination.
                opening = np.clip(
                    opening, self.gripper.closed_pct, self.release_threshold - 1.0
                )

        delta = goal - previous[:5]
        cmd = previous[:5] + delta * min(1, speed / max(0.001, np.max(abs(delta))))
        command = np.r_[cmd, opening]
        if self.drive.calibrated:
            command = self.drive.follower(command)
        return self.targets.demonstration(command, follower)


class PlacementExpert:
    """Only the simulator and the last applied command determine the next command."""

    version = 6

    def __init__(self, targets=None, *, binary_gripper=False):
        self.binary_gripper = BinaryGripper() if binary_gripper else None
        self.targets = targets or JointTargets(**compose_run("training").targets)
        self.reset()

    def reset(self, *, resume_motion=False):
        self.hands = {}

    @property
    def close_intents(self):
        return {side: hand.close_intent for side, hand in self.hands.items()}

    @property
    def phases(self):
        return {s: h.phase for s, h in self.hands.items()}

    def act(self, env, previous):
        """Return a flat vector in env.arms order given the last applied command."""
        if env.task != self.task:
            raise ValueError("Wrong environment")
        # Re-read kinematics on every tick, including the shoulder origin.
        self.hands = {
            side: PickPlace(env, side, role, self.targets, self.binary_gripper)
            for side, role in self.assign(env).items()
        }
        # A recovered placement can be complete without a recorded carry.
        # Let the second arm start in that case, including after a restart.
        first = next(iter(self.hands.values()))
        last = dict(zip(env.arms, np.asarray(previous).reshape(-1, 6), strict=True))
        commands = {}
        for side, hand in self.hands.items():
            prev = last[side]
            go = (
                hand is first
                or first.phase == "done"
                or first.role in env.carried[first.side]
                or env.cubes[first.role].pose.p[2] > 0.068
                # A binary opening alone cannot authorize the second pickup.
                or (not self.binary_gripper and prev[5] > 30)
            )
            # Yield the common pickup area again if the first hand drops its cube.
            if (
                hand is not first
                and first.role in env.carried[first.side]
                and first.phase in ("approach", "descend", "close")
                and hand.role not in env.carried[hand.side]
            ):
                go = False
            commands[side] = hand.act(env, vector(prev), go)
        return np.concatenate([commands[s] for s in env.arms])


class StackExpert(PlacementExpert):
    """Stack red on green using the active right follower."""

    version = 7
    task = "stack"

    def assign(self, env):
        return {"right": "red"}


class SortExpert(PlacementExpert):
    """Each cube travels to its own outer zone with the corresponding arm."""

    version = 7
    task = "sort"

    def assign(self, env):
        return {env.destinations[role]: role for role in ("red", "green")}
