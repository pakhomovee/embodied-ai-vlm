"""Pick up tabletop cubes using the calibrated cameras in the TA simulator."""

from dataclasses import dataclass

import numpy as np
from sapien.physx import PhysxRigidDynamicComponent
from scipy.optimize import least_squares

from experiments.lerobot_cube_localization.localize import (
    COLORS,
    HALF,
    Controller,
    CubeScene,
    Track,
    capture,
    estimates,
    observe_wrist,
)
from so101.config import compose_run
from so101.simulator.cube_env import Cube, CubeEnv

MODE = "auto"  # "safe" for overhead only, "unsafe" for side only, "auto" to select by reach
SEEDS = (3, 7, 21)
TARGET = None  # Set a detection label such as "red 3" to pick one cube per seed.
OPEN_RAD = 0.50
HOVER_M = 0.095
LIFT_M = 0.075
SIDE_TILTS_DEG = (65, 55, 45)
SIDE_INSERT_M = 0.008
UP = np.array([0., 0., 1.])
# The URDF frame is on the fixed finger. This point sits between the jaws
# at cube width, 5 mm behind the end of the fingers.
PINCH_POINT = np.array([-0.015, 0., -0.005])


class PickupScene(CubeScene, CubeEnv):
    def spawn(self, seed):
        self._prepare_contacts()
        return super().spawn(seed)


@dataclass
class Plan:
    start: np.ndarray
    approach: list[np.ndarray]
    lift: list[np.ndarray]
    tilt: float


class PickupController(Controller):
    def __init__(self, env):
        super().__init__(env)
        self.jaw = self.arm.get_active_joints()[-1]

    def step(self):
        # Compensate the arm's own weight while leaving the jaw on its drive.
        force = self.arm.compute_passive_force(gravity=True, coriolis_and_centrifugal=False)
        force[-1] = 0
        self.arm.set_qf(force)
        super().step()

    def fk(self, q):
        return self.root @ self.ik.forward_kinematics(np.rad2deg(q))

    def pose_goal(self, point, advance, closing, seed, tilt_tolerance):
        def residual(q):
            pose = self.fk(q)
            return np.r_[
                320 * (pose[:3, :3] @ PINCH_POINT + pose[:3, 3] - point),
                4 * (pose[:3, 2] - advance),
                2 * (pose[:3, 0] - closing),
            ]

        fit = least_squares(residual, np.clip(seed, *self.limits),
                            bounds=self.limits, max_nfev=65)
        pose = self.fk(fit.x)
        if (np.linalg.norm(residual(fit.x)[:3]) / 320 <= 0.0025
                and pose[:3, 2] @ advance >= np.cos(np.deg2rad(tilt_tolerance))
                and pose[:3, 0] @ closing >= np.cos(np.deg2rad(12))):
            return fit.x
        return None

    def plan(self, fit, mode):
        xy, yaw = fit[:2], fit[2]
        radial = xy - self.root[:2, 3]
        radial /= np.linalg.norm(radial)
        current = self.joints_now()
        if mode == "safe":
            # Choose a pair of parallel faces and put the fixed jaw on either side.
            options = [(0, yaw + k * np.pi / 2) for k in range(4)]
        else:
            # Roll the hand sideways with the camera mount above the fingers.
            sideways = np.arctan2(radial[1], radial[0]) + np.pi / 2
            options = [(tilt, sideways) for tilt in SIDE_TILTS_DEG]

        for tilt, angle in options:
            pitch = np.deg2rad(tilt)
            advance = np.r_[radial * np.sin(pitch), -np.cos(pitch)]
            closing = np.array([np.cos(angle), np.sin(angle), 0.])
            center = np.r_[xy, 0.019 if mode == "safe" else 0.018]
            if mode == "safe":
                start_point = np.r_[xy, HOVER_M]
            else:
                # Leave space for a rotated cube's near corner at the fixed
                # finger and insert far enough for the open moving pad to pass it.
                center += 0.006 * closing + SIDE_INSERT_M * advance
                start_point = center - 0.037 * advance
            lift_point = center + (LIFT_M if mode == "safe" else 0.090) * UP
            approach_points = list(np.linspace(start_point, center, 7))
            if mode == "unsafe":
                raised = start_point + 0.07 * UP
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
                return Plan(goals[0], goals[1:split], goals[split:], tilt)
        return None

    def scan_top(self, track):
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
                             150 * max(0., 0.10 - ray[0]),
                             150 * max(0., 0.045 - tip[2, 3]),
                             0. if roll is None else 9 * (q[4] - roll)]

            goal = least_squares(residual, current, bounds=self.limits, max_nfev=65).x
            eye = self.fk(goal) @ self.mount
            tilt = np.rad2deg(np.arccos(np.clip(-eye[2, 0], -1, 1)))
            if tilt > 42 or not self.move(goal):
                continue
            if roll_center is None:
                roll_center = self.joints_now()[4]
            observe_wrist(self, track, f"overhead camera {tilt:.0f} deg from vertical", False)
        return bool(track.wrist_xy)

    def scan_side(self, track):
        roll_center = None
        for offset in (0, 20, -20, 0):
            roll = None if roll_center is None else roll_center + np.deg2rad(offset)
            goal = self.point_goal(track.estimate[:2], roll=roll)
            if goal is None or not self.move(goal):
                continue
            if roll_center is None:
                roll_center = self.joints_now()[4]
            observe_wrist(self, track, "side camera", False)
        return bool(track.wrist_xy)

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


def pick_up(arm, track, mode):
    if mode != "unsafe":
        overhead = arm.plan(track.estimate, "safe")
        if mode == "auto":
            mode = "safe" if overhead is not None else "unsafe"
        elif overhead is None:
            return mode, "overhead approach unreachable"
    print(f"  {mode} mode")
    scan = arm.scan_top if mode == "safe" else arm.scan_side
    if not scan(track):
        return mode, "wrist refinement failed"
    plan = arm.plan(track.estimate, mode)
    if plan is None:
        return mode, "refined approach unreachable"

    print(f"  approach {plan.tilt:.0f} deg from vertical")
    if not arm.follow([plan.start], tolerance_deg=1.5):
        return mode, "pregrasp motion did not settle"
    arm.set_jaw(OPEN_RAD if mode == "safe" else 0.56)
    if not arm.follow(plan.approach, tolerance_deg=2.5):
        return mode, "approach motion did not settle"
    arm.set_jaw(float(arm.jaw.get_limits()[0, 0]))
    if not arm.follow(plan.lift, tolerance_deg=2.5, step_rad=0.0015):
        return mode, "lift motion did not settle"
    return mode, None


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
        _, grasped = env.grasp(env.contacts(cube))
        held += grasped and height >= env.config.height_m
    print(f"  hold {held}/{required} ticks, min bottom height {1000 * min_height:.1f} mm")
    return "lifted" if held == required else "cube did not stay lifted"


def run(env, seeds, mode):
    summary = {}
    for seed in seeds:
        env.reset(seed=seed)
        view = capture(env.world.scene, env.world.front)
        tracks = [
            Track(color, f"{color} {index}", fit, fit.copy(), [])
            for color in COLORS
            for index, fit in enumerate(sorted(estimates(view, color), key=lambda fit: fit[1]), 1)
        ]
        selected = [track for track in tracks if TARGET is None or track.label == TARGET]
        if TARGET is not None and not selected:
            print(f"Seed {seed}: target {TARGET!r} missing")
        # Reset between trials so a failed attempt cannot move another target.
        for track in selected:
            env.reset(seed=seed)
            print(f"Seed {seed}, {track.label}, XY {track.overhead[:2].round(4)} m", flush=True)
            arm = PickupController(env)
            cube = min((cube for color, cube in env.fixtures if color == track.color),
                       key=lambda cube: np.linalg.norm(track.overhead[:2] - cube.pose.p[:2]))
            body = cube.find_component_by_type(PhysxRigidDynamicComponent)
            used, result = pick_up(arm, track, mode)
            if result is None:
                result = score_hold(env, arm, Cube(body, body.get_collision_shapes()[0]))
            print(f"  result: {result}", flush=True)
            summary.setdefault(used, []).append(result == "lifted")
        print(f"Seed {seed}: detected {len(tracks)}/{len(env.fixtures)} cubes", flush=True)
    for used, results in summary.items():
        print(f"{used}: lifted {sum(results)}/{len(results)}")


def main():
    if MODE not in ("auto", "safe", "unsafe"):
        raise ValueError('Set MODE to "auto", "safe", or "unsafe"')
    env = PickupScene(compose_run("lift_env", ["setup=ta_refined"]), ("right",), "pick up cubes")
    try:
        env.capture_images = False
        run(env, SEEDS, MODE)
    finally:
        env.close()


if __name__ == "__main__":
    main()
