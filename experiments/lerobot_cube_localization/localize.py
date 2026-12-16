"""Localize tabletop cubes from overhead and wrist RGB in the TA simulator."""

from dataclasses import dataclass
from functools import cached_property
from itertools import product

import cv2
import numpy as np
import sapien
from lerobot.model.kinematics import RobotKinematics
from scipy.optimize import least_squares

from experiments.lerobot_kinematics.interactive import URDF
from so101.config import compose_run
from so101.simulator.environment import TabletopEnv
from so101.simulator.objects import block_catalog, build_block
from so101.simulator.wrist import OPTICAL

HALF = 0.015
CORNERS = HALF * np.array(list(product((-1, 1), repeat=3)))
DIRECTIONS = np.array([(np.cos(a), np.sin(a)) for a in np.arange(16) * np.pi / 8])
KERNEL = np.ones((3, 3), np.uint8)
SCANS_DEG = (0, 20, -20, 0)
SEED = 3
SHOW_WINDOWS = True
COLORS = {
    "red": ((0, 11), (169, 179)),
    "green": ((34, 84),),
    "blue": ((94, 140),),
}
FIXTURES = (
    ("red", "red_cube", (0.228, 0.071)),
    ("green", "green_cube", (0.241, 0.131)),
    ("blue", "block_t", (0.215, 0.184)),
    ("red", "red_cube", (0.225, 0.251)),
    ("red", "block_g", (0.296, 0.309)),
)
TRACK_RADIUS_M = 0.012


class CubeScene(TabletopEnv):
    task = "cube_localization"

    def fixture_pose(self, xy, yaw):
        return sapien.Pose([*xy, 0], [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])

    def spawn(self, seed):
        rng = np.random.default_rng(seed)
        catalog = block_catalog(self.station.objects)
        self.fixtures = []
        for color, specimen, xy in FIXTURES:
            yaw = rng.uniform(-np.pi, np.pi)
            xy = np.array(xy) + rng.uniform(-0.004, 0.004, 2)
            pose = self.fixture_pose(xy, yaw)
            cube = build_block(self.world.scene, catalog[specimen],
                               settings=self.station.objects, pose=pose)
            self.fixtures.append((color, cube))
        for _ in range(self.config.cube_settle_steps):
            self.world.scene.step()
        return {}


@dataclass
class View:
    rgb: np.ndarray
    intrinsic: np.ndarray
    pose: np.ndarray

    @cached_property
    def color_image(self):
        """Correct global color cast using the station's nearly neutral surfaces."""
        samples = self.rgb[::4, ::4].reshape(-1, 3).astype(np.float32)
        peak = samples.max(axis=1)
        neutral = ((peak >= 12) & (peak < 250)
                   & (samples.min(axis=1) >= 0.55 * peak))
        gain = np.ones(3)
        if neutral.sum() >= 0.05 * len(samples):
            ratios = samples[neutral] / peak[neutral, None]
            channels = np.median(ratios, axis=0)
            gain = channels.min() / channels
        balanced = np.rint(self.rgb * gain).astype(np.uint8)
        return cv2.cvtColor(balanced, cv2.COLOR_RGB2HSV)

    def project(self, points):
        optical = (points - self.pose[:3, 3]) @ self.pose[:3, :3] @ OPTICAL
        pixels = optical @ self.intrinsic.T
        return pixels[..., :2] / pixels[..., 2, None]

    def at_cube_height(self, pixel):
        optical = np.linalg.solve(self.intrinsic, [*pixel, 1])
        direction = self.pose[:3, :3] @ OPTICAL @ optical
        origin = self.pose[:3, 3]
        return (origin + direction * (HALF - origin[2]) / direction[2])[:2]


def capture(scene, camera):
    scene.update_render()
    camera.take_picture()
    rgb = np.rint(camera.get_picture("Color")[..., :3].clip(0, 1) * 255).astype(np.uint8)
    return View(rgb, camera.get_intrinsic_matrix(), camera.get_global_pose().to_transformation_matrix())


def contours(view, color):
    hsv = view.color_image
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLORS[color]:
        # Hue and saturation carry the color class. Keep a small signal floor
        # to exclude pixels where quantization dominates the channel ratios.
        mask |= cv2.inRange(hsv, (lo, 76, 12), (hi, 255, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
    found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(found, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(contour)
        if cv2.contourArea(contour) >= 45 and min(x, y) > 0:
            if x + w < mask.shape[1] and y + h < mask.shape[0]:
                yield contour[:, 0].astype(float) + 0.5


def support(points):
    return (points @ DIRECTIONS.T).max(axis=0)


def estimates(view, color, prior=None):
    """Fit the silhouette of a known-size cube resting flat on the table."""
    for contour in contours(view, color):
        observed = support(contour)
        midpoint = (contour.min(axis=0) + contour.max(axis=0)) / 2
        center = view.at_cube_height(midpoint) if prior is None else prior[:2]
        if not np.isfinite(center).all():
            continue

        def residual(params):
            x, y, yaw = params
            c, s = np.cos(yaw), np.sin(yaw)
            vertices = CORNERS @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            return support(view.project(vertices + [x, y, HALF])) - observed

        radius = 0.035 if prior is None else 0.018
        yaw = 0 if prior is None else prior[2]
        fits = [
            least_squares(residual, [*center, start], loss="soft_l1", f_scale=2,
                          bounds=([*(center - radius), yaw - np.pi / 2],
                                  [*(center + radius), yaw + np.pi / 2]))
            for start in (yaw, yaw + np.pi / 4)
        ]
        fit = min(fits, key=lambda result: result.cost)
        size_px = np.ptp(contour, axis=0).max()
        if np.sqrt(np.mean(fit.fun**2)) <= max(1.6, 0.035 * size_px):
            yield fit.x


class Controller:
    def __init__(self, env, side="right"):
        self.scene = env.world.scene
        self.arm = getattr(env.world, side)
        self.joints = self.arm.get_active_joints()[:5]
        self.limits = np.array([joint.get_limits()[0] for joint in self.joints]).T
        self.root = self.arm.get_root_pose().to_transformation_matrix()
        self.ik = RobotKinematics(str(URDF), target_frame_name="gripper_frame_link",
                                  joint_names=[joint.name for joint in self.joints])
        self.camera = env.world.left_wrist if side == "left" else env.world.wrist
        self.gripper = next(link for link in self.arm.links if link.name == "gripper_frame_link")
        self.mount = np.linalg.solve(self.gripper.entity_pose.to_transformation_matrix(),
                                     self.camera.get_global_pose().to_transformation_matrix())

    def joints_now(self):
        return self.arm.get_qpos()[:5].astype(float)

    def solve(self, xy, tip_goal, *, hover=False, roll=None):
        """Solve for tip position and wrist-camera aim with the five arm joints."""
        point = np.r_[xy, HALF]

        def geometry(q):
            tip = self.root @ self.ik.forward_kinematics(np.rad2deg(q))
            eye = tip @ self.mount
            ray = eye[:3, :3].T @ (point - eye[:3, 3])
            return tip, ray

        def residual(q):
            tip, ray = geometry(q)
            errors = np.r_[(tip[:3, 3] - tip_goal) * 220, ray[1:] * (45 if hover else 100),
                           min(0.0, ray[0] - 0.07) * 150]
            if roll is not None:
                errors = np.r_[errors, 12 * (q[4] - roll)]
            return errors

        current = np.clip(self.joints_now(), *self.limits)
        seeds = [current]
        for offset in (-1.3, 1.3):
            seeds.append(np.clip(current + [0, 0, 0, 0, offset], *self.limits))
        candidates = []
        for seed in seeds:
            fit = least_squares(residual, seed, bounds=self.limits, max_nfev=75)
            tip, ray = geometry(fit.x)
            if (np.linalg.norm(tip[:3, 3] - tip_goal) < 0.015
                    and ray[0] > 0.07 and np.linalg.norm(ray[1:] / ray[0]) < 0.15
                    and (roll is None or abs(fit.x[4] - roll) < np.deg2rad(6))):
                candidates.append(fit)
        if candidates:
            return min(candidates, key=lambda fit: fit.cost + 0.01 * np.linalg.norm(fit.x - current)).x
        return None

    def point_goal(self, xy, roll=None):
        """Aim from progressively shorter reaches along the target bearing."""
        base = self.root[:2, 3]
        delta = xy - base
        distance = np.linalg.norm(delta)
        direction = delta / max(distance, 1e-6)
        reach = min(0.235, max(0, distance - 0.035))
        for radius, height in ((reach, 0.090), (reach, 0.125), (reach - 0.035, 0.110),
                               (reach - 0.070, 0.140)):
            tip = np.r_[base + direction * max(radius, 0), height]
            goal = self.solve(xy, tip, roll=roll)
            if goal is not None:
                return goal
        return None

    def step(self):
        self.scene.step()

    def move(self, goal, *, tolerance_deg=0.8, step_rad=0.012):
        current = self.joints_now()
        steps = max(1, int(np.ceil(np.max(np.abs(goal - current)) / step_rad)))
        for fraction in np.linspace(0, 1, steps + 1)[1:]:
            for joint, angle in zip(self.joints, current + fraction * (goal - current), strict=True):
                joint.set_drive_target(float(angle))
            self.step()
        for _ in range(360):
            self.step()
            if np.max(np.abs(self.joints_now() - goal)) < np.deg2rad(tolerance_deg):
                return True
        return False


def show(title, view, label, point=None):
    frame = cv2.cvtColor(view.rgb, cv2.COLOR_RGB2BGR)
    if point is not None:
        pixel = tuple(np.rint(view.project(np.r_[point[:2], HALF])).astype(int))
        cv2.drawMarker(frame, pixel, (255, 255, 255), cv2.MARKER_CROSS, 18, 2)
    cv2.putText(frame, label, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (255, 255, 255), 2)
    cv2.imshow(title, frame)


@dataclass
class Track:
    color: str
    label: str
    overhead: np.ndarray
    estimate: np.ndarray
    wrist_xy: list

    def refine(self, view):
        # Anchor identity to the overhead detection even when the wrist estimate changes.
        candidates = (
            fit for fit in estimates(view, self.color, self.estimate)
            if np.linalg.norm(fit[:2] - self.overhead[:2]) <= TRACK_RADIUS_M
        )
        refined = min(candidates, key=lambda fit: np.linalg.norm(fit[:2] - self.estimate[:2]),
                      default=None)
        if refined is not None:
            self.wrist_xy.append(refined[:2])
            self.estimate[:2] = np.median(self.wrist_xy, axis=0)
        return refined


def observe_wrist(arm, track, label, show_windows):
    wrist = capture(arm.scene, arm.camera)
    refined = track.refine(wrist)
    roll = np.rad2deg(arm.joints_now()[4])
    result = f"XY {track.estimate[:2].round(4)} m" if refined is not None else "cube fit rejected"
    print(f"  {label}: wrist roll {roll:.1f} deg, {result}")
    if show_windows:
        show("Robot wrist", wrist, f"{track.label} | {label}", refined)
        return cv2.waitKey(500) != 27
    return True


def scan(arm, track, show_windows):
    """Return False only when the operator cancels."""
    aim = arm.point_goal(track.estimate[:2])
    if aim is not None and arm.move(aim):
        if not observe_wrist(arm, track, "aim", show_windows):
            return False
    else:
        print("  Initial aiming pose unavailable")

    for hover in (True, False):
        mode = "hover" if hover else "pointing scan"
        if not hover:
            print("  Falling back to a pointing scan")
        roll_center = None
        for offset in SCANS_DEG:
            xy = track.estimate[:2]
            roll = None if roll_center is None else roll_center + np.deg2rad(offset)
            if hover:
                goal = arm.solve(xy, np.r_[xy, 0.095], hover=True, roll=roll)
            else:
                goal = arm.point_goal(xy, roll=roll)
            if goal is None or not arm.move(goal):
                print(f"  {mode} {offset:+d} deg: pose unavailable")
                if hover or roll_center is None:
                    break
                continue
            if roll_center is None:
                roll_center = arm.joints_now()[4]
            label = f"{mode} {offset:+d} deg"
            if hover:
                error = 1000 * np.linalg.norm(arm.gripper.entity_pose.p[:2] - xy)
                label += f" (tip offset {error:.1f} mm)"
            if not observe_wrist(arm, track, label, show_windows):
                return False
        else:
            return True
    return True


def run(env, show_windows):
    world = env.world
    arm = Controller(env)
    home = arm.joints_now()
    top = capture(world.scene, world.front)
    tracks = []
    for color in COLORS:
        detections = sorted(estimates(top, color), key=lambda fit: fit[1])
        for index, fit in enumerate(detections, start=1):
            tracks.append(Track(color, f"{color} {index}", fit, fit.copy(), []))
    print(f"Overhead detections: {len(tracks)}")
    initial_xy = [(color, cube, cube.pose.p[:2].copy()) for color, cube in env.fixtures]
    for track in tracks:
        print(f"{track.label}: overhead XY {track.overhead[:2].round(4)} m")
        if show_windows:
            show("Overhead", top, track.label, track.overhead)
            if cv2.waitKey(1) == 27:
                return
        if not scan(arm, track, show_windows):
            return

        # Match to fixtures only after motion, for scoring.
        matching = [(cube, xy) for color, cube, xy in initial_xy if color == track.color]
        if matching:
            cube, start = min(matching, key=lambda item: np.linalg.norm(track.overhead[:2] - item[1]))
            truth = cube.pose.p[:2]
            top_error = 1000 * np.linalg.norm(track.overhead[:2] - start)
            wrist_result = (f"{1000 * np.linalg.norm(track.estimate[:2] - truth):.1f} mm"
                            if track.wrist_xy else "unavailable")
            drift = 1000 * np.linalg.norm(truth - start)
            print(f"  simulator error: overhead {top_error:.1f} mm, wrist {wrist_result}, cube drift {drift:.1f} mm")
        if not arm.move(home):
            print("Arm did not settle at home")
            return
    if show_windows:
        while cv2.waitKey(100) < 0:
            if cv2.getWindowProperty("Overhead", cv2.WND_PROP_VISIBLE) < 1:
                break


def main():
    env = CubeScene(compose_run("lift_env", ["setup=ta_refined"]), ("right",), "localize cubes")
    try:
        env.capture_images = False
        env.reset(seed=SEED)
        run(env, SHOW_WINDOWS)
    except KeyboardInterrupt:
        print("\nStopped cube localization.")
    finally:
        cv2.destroyAllWindows()
        env.close()


if __name__ == "__main__":
    main()
