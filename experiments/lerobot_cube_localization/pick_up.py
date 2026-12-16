"""Pick up tabletop cubes using the calibrated cameras in the TA simulator."""

from argparse import ArgumentParser
from dataclasses import dataclass, field
from itertools import chain

import numpy as np
from sapien.physx import PhysxRigidDynamicComponent
from scipy.optimize import least_squares

from experiments.lerobot_cube_localization.localize import (
    COLORS,
    HALF,
    Controller,
    CubeScene,
    capture,
    estimates,
)
from so101.config import compose_run
from so101.simulator.cube_env import Cube, CubeEnv

MODE = "auto"  # "safe" for overhead only, "unsafe" for side only, "auto" to select by reach
SEEDS = (3, 7, 21)
TARGET = None  # Set a detection label such as "red 3" to pick one cube per seed.
ACQUIRE_RADIUS_M = 0.030
TRACK_RADIUS_M = 0.008
OPEN_RAD = 0.50
HOVER_M = 0.095
LIFT_M = 0.075
UP = np.array([0., 0., 1.])
# The URDF frame is on the fixed finger. This point sits between the jaws
# at cube width, 5 mm behind the end of the fingers.
PINCH_POINT = np.array([-0.015, 0., -0.005])


class PickupScene(CubeScene, CubeEnv):
    def fixture_pose(self, xy, yaw):
        if self.arms == ("left",):
            # Reflect the seeded layout across the center of the working area.
            xy = (xy[0], self.station.layout.working_width_m - xy[1])
            yaw = -yaw
        return super().fixture_pose(xy, yaw)

    def spawn(self, seed):
        self._prepare_contacts()
        return super().spawn(seed)


@dataclass
class PickupTrack:
    color: str
    label: str
    overhead: np.ndarray
    wrist_fits: list[np.ndarray] = field(default_factory=list)

    @property
    def estimate(self):
        if not self.wrist_fits:
            return self.overhead
        fits = np.asarray(self.wrist_fits)
        # A flat cube has the same silhouette after any 90° turn.
        anchor = fits[0, 2]
        yaw = anchor + np.median((fits[:, 2] - anchor + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        return np.r_[np.median(fits[:, :2], axis=0), yaw]

    def refine(self, view):
        xy = self.estimate[:2]
        candidates = list(estimates(view, self.color))
        nearest = min(candidates, key=lambda fit: np.linalg.norm(fit[:2] - xy), default=None)
        radius = TRACK_RADIUS_M if self.wrist_fits else ACQUIRE_RADIUS_M
        if nearest is not None and np.linalg.norm(nearest[:2] - xy) <= radius:
            self.wrist_fits.append(nearest)
            return True
        return False


@dataclass
class Plan:
    start: np.ndarray
    approach: list[np.ndarray]
    lift: list[np.ndarray]
    tilt: float


class PickupController(Controller):
    def __init__(self, env, side):
        super().__init__(env, side)
        self.side = side
        self.jaw = self.arm.get_active_joints()[-1]

    def step(self):
        # Compensate the arm's own weight while leaving the jaw on its drive.
        force = self.arm.compute_passive_force(gravity=True, coriolis_and_centrifugal=False)
        force[-1] = 0
        self.arm.set_qf(force)
        super().step()

    def fk(self, q):
        return self.root @ self.ik.forward_kinematics(np.rad2deg(q))

    def target_in_base(self, fit):
        x, y, yaw = fit
        c, s = np.cos(yaw), np.sin(yaw)
        target = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, HALF], [0, 0, 0, 1]])
        return np.linalg.solve(self.root, target)

    def observe(self, track, label):
        view = capture(self.scene, self.camera)
        view.pose = self.fk(self.joints_now()) @ self.mount
        accepted = track.refine(view)
        roll = np.rad2deg(self.joints_now()[4])
        result = f"XY {track.estimate[:2].round(4)} m" if accepted else "cube fit rejected"
        print(f"  {label}: wrist roll {roll:.1f} deg, {result}")

    def pose_goal(self, point, advance, closing, seed, tilt_tolerance):
        def residual(q):
            pose = self.ik.forward_kinematics(np.rad2deg(q))
            return np.r_[
                320 * (pose[:3, :3] @ PINCH_POINT + pose[:3, 3] - point),
                4 * (pose[:3, 2] - advance),
                2 * (pose[:3, 0] - closing),
            ]

        fit = least_squares(residual, np.clip(seed, *self.limits),
                            bounds=self.limits, max_nfev=65)
        pose = self.ik.forward_kinematics(np.rad2deg(fit.x))
        if (np.linalg.norm(residual(fit.x)[:3]) / 320 <= 0.0025
                and pose[:3, 2] @ advance >= np.cos(np.deg2rad(tilt_tolerance))
                and pose[:3, 0] @ closing >= np.cos(np.deg2rad(12))):
            return fit.x
        return None

    def plans(self, target, mode):
        cube_center = target[:3, 3]
        up = target[:3, 2]
        radial = cube_center - (cube_center @ up) * up
        radial /= np.linalg.norm(radial)
        current = self.joints_now()
        if mode == "safe":
            x_axis, y_axis = target[:3, 0], target[:3, 1]
            options = [(0, axis) for axis in (x_axis, y_axis, -x_axis, -y_axis)]
        else:
            # Roll the hand sideways with the camera mount above the fingers.
            sideways = np.cross(up, radial)
            alignment = np.max(np.abs(sideways @ target[:3, :2]))
            face_angle = np.arccos(np.clip(alignment, 0, 1))
            # Give the pads a steeper approach to a leading corner.
            tilts = (55, 65, 45) if face_angle > np.deg2rad(39) else (65, 55, 45)
            options = [(tilt, sideways) for tilt in tilts]

        for tilt, closing in options:
            pitch = np.deg2rad(tilt)
            advance = radial * np.sin(pitch) - up * np.cos(pitch)
            pinch_height = 0.019 if mode == "safe" else 0.018
            center = cube_center + (pinch_height - HALF) * up
            if mode == "safe":
                start_point = cube_center + (HOVER_M - HALF) * up
            else:
                # Leave space for a rotated cube's near corner at the fixed
                # finger and insert far enough for the open moving pad to pass it.
                center += 0.006 * closing + 0.008 * advance
                start_point = center - 0.037 * advance
            lift_point = center + (LIFT_M if mode == "safe" else 0.090) * up
            approach_points = list(np.linspace(start_point, center, 7))
            if mode == "unsafe":
                raised = start_point + 0.07 * up
                approach_points = [*np.linspace(raised, start_point, 6)[:-1], *approach_points]
            lift_points = np.linspace(center, lift_point, 7)[1:]
            seed = current.copy()
            if mode == "unsafe":
                seed[3] -= pitch
                seed[4] = -np.pi / 2
            goals = []
            tilt_tolerance = 5 if mode == "safe" else 8
            for point in [*approach_points, *lift_points]:
                goal = self.pose_goal(point, advance, closing, seed, tilt_tolerance)
                if goal is None:
                    break
                goals.append(goal)
                seed = goal
            else:
                split = len(approach_points)
                yield Plan(goals[0], goals[1:split], goals[split:], tilt)

    def scan_top(self, track, *, distance=0.10):
        """Keep the optical axis near vertical while taking rotated overhead views."""
        roll_center = None
        for offset in (0, 18, -18, 0):
            xy = track.estimate[:2]
            current = np.clip(self.joints_now(), *self.limits)
            roll = None if roll_center is None else roll_center + np.deg2rad(offset)

            def residual(q):
                tip = self.fk(q)
                eye = tip @ self.mount
                ray = eye[:3, :3].T @ (np.r_[xy, HALF] - eye[:3, 3])
                return np.r_[300 * ray[1:], 8 * (eye[:3, 0] + UP),
                             150 * max(0., distance - ray[0]),
                             150 * max(0., 0.045 - tip[2, 3]),
                             0. if roll is None else 9 * (q[4] - roll)]

            goal = least_squares(residual, current, bounds=self.limits, max_nfev=65).x
            eye = self.fk(goal) @ self.mount
            tilt = np.rad2deg(np.arccos(np.clip(-eye[2, 0], -1, 1)))
            if tilt > 42 or not self.move(goal):
                continue
            if roll_center is None:
                roll_center = self.joints_now()[4]
            self.observe(track, f"overhead camera {tilt:.0f} deg from vertical")

    def scan_side(self, track):
        roll_center = None
        for offset in (0, 20, -20, 0):
            roll = None if roll_center is None else roll_center + np.deg2rad(offset)
            goal = self.point_goal(track.estimate[:2], roll=roll)
            if goal is None or not self.move(goal):
                continue
            if roll_center is None:
                roll_center = self.joints_now()[4]
            self.observe(track, "side camera")

    def follow(self, goals, *, tolerance_deg, step_rad=0.012):
        for i, goal in enumerate(goals):
            if not self.move(goal, tolerance_deg=tolerance_deg, step_rad=step_rad):
                error = np.rad2deg(self.joints_now() - goal)
                print(f"  waypoint {i} error {error.round(1)} deg, "
                      f"tip {self.gripper.entity_pose.p.round(3)} m")
                return False
        return True

    def set_jaw(self, angle):
        start = self.arm.get_qpos()[-1]
        for target in np.linspace(start, angle, 55)[1:]:
            self.jaw.set_drive_target(float(target))
            self.step()
        for _ in range(90):
            self.step()


def refine_target(arm, track, mode):
    scan_mode = mode
    if mode == "auto":
        coarse = arm.target_in_base(track.overhead)
        scan_mode = "safe" if next(arm.plans(coarse, "safe"), None) is not None else "unsafe"
    scan = arm.scan_top if scan_mode == "safe" else arm.scan_side
    scan(track)
    if len(track.wrist_fits) < 2:
        # Back the camera away to fit a larger tabletop patch in the image.
        arm.scan_top(track, distance=0.20)
    if len(track.wrist_fits) < 2 and scan_mode == "safe":
        arm.scan_side(track)
    if len(track.wrist_fits) < 2:
        return scan_mode, None

    target = arm.target_in_base(track.estimate)
    print(f"  locked wrist target in robot base: XYZ {target[:3, 3].round(4)} m")
    return scan_mode, target


def execute_grasp(arm, plan, mode):
    print(f"  approach {plan.tilt:.0f} deg from vertical")
    if not arm.follow([plan.start], tolerance_deg=1.5):
        return "pregrasp motion did not settle"
    arm.set_jaw(OPEN_RAD if mode == "safe" else 0.56)
    if not arm.follow(plan.approach, tolerance_deg=2.5):
        return "approach motion did not settle"
    arm.set_jaw(float(arm.jaw.get_limits()[0, 0]))
    if not arm.follow(plan.lift, tolerance_deg=2.5, step_rad=0.0015):
        return "lift motion did not settle"
    return None


def score_hold(env, arm, cube):
    hz = env.station.scene.physics_hz
    for _ in range(round(0.2 * hz)):
        arm.step()
    required = round(0.5 * hz)
    min_height = float("inf")
    held = 0
    for _ in range(required):
        arm.step()
        height = float(cube.bounds()[0][2])
        min_height = min(min_height, height)
        _, grasped = env.grasp(env.contacts(cube), side=arm.side)
        held += grasped and height >= env.config.height_m
    print(f"  hold {held}/{required} ticks, min bottom height {1000 * min_height:.1f} mm")
    return "lifted" if held == required else "cube did not stay lifted"


def run_trial(env, seed, track, mode):
    side, = env.arms
    arm = PickupController(env, side)
    scan_mode, target = refine_target(arm, track, mode)
    if target is None:
        return scan_mode, "wrist refinement failed"

    auto = mode == "auto"
    mode = "safe" if auto else mode
    plans = arm.plans(target, mode)
    first = next(plans, None)
    if auto and first is None:
        mode = "unsafe"
        plans = arm.plans(target, mode)
        first = next(plans, None)
    print(f"  {mode} mode")
    if first is None:
        return mode, "refined approach unreachable"

    for attempt, plan in enumerate(chain((first,), plans), 1):
        if attempt > 1:
            print(f"  retrying with another grasp after {result}")
            env.reset(seed=seed)
            arm = PickupController(env, side)
        cube = min((cube for color, cube in env.fixtures if color == track.color),
                   key=lambda cube: np.linalg.norm(track.overhead[:2] - cube.pose.p[:2]))
        body = cube.find_component_by_type(PhysxRigidDynamicComponent)
        result = execute_grasp(arm, plan, mode)
        if result is None:
            result = score_hold(env, arm, Cube(body, body.get_collision_shapes()[0]))
        if result == "lifted":
            break
    return mode, result


def run(env, seeds, mode):
    side, = env.arms
    summary = {}
    for seed in seeds:
        env.reset(seed=seed)
        view = capture(env.world.scene, env.world.front)
        tracks = [
            PickupTrack(color, f"{color} {index}", fit)
            for color in COLORS
            for index, fit in enumerate(
                sorted(estimates(view, color), key=lambda fit: fit[1], reverse=side == "left"), 1
            )
        ]
        selected = [track for track in tracks if TARGET is None or track.label == TARGET]
        if TARGET is not None and not selected:
            print(f"Seed {seed}: target {TARGET!r} missing")
        # Reset between trials so a failed attempt cannot move another target.
        for track in selected:
            env.reset(seed=seed)
            print(f"Seed {seed}, {track.label}, XY {track.overhead[:2].round(4)} m", flush=True)
            used, result = run_trial(env, seed, track, mode)
            print(f"  result: {result}", flush=True)
            summary.setdefault(used, []).append(result == "lifted")
        print(f"Seed {seed}: detected {len(tracks)}/{len(env.fixtures)} cubes", flush=True)
    for used, results in summary.items():
        print(f"{used}: lifted {sum(results)}/{len(results)}")


def main(side="right"):
    if MODE not in ("auto", "safe", "unsafe"):
        raise ValueError('Set MODE to "auto", "safe", or "unsafe"')
    env = PickupScene(compose_run("lift_env", ["setup=ta_refined"]), (side,), "pick up cubes")
    try:
        env.capture_images = False
        run(env, SEEDS, MODE)
    finally:
        env.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("left", "right"), default="right",
                        help="arm to use (default: right)")
    main(parser.parse_args().arm)
