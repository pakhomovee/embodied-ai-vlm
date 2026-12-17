"""Shared wrist search and pickup primitives adapted from lerobot_cube_localization."""

from dataclasses import dataclass, field
import numpy as np
from scipy.optimize import least_squares
from lerobot.model.kinematics import RobotKinematics
from calibration.manual import URDF, NAMES
from vision import COLORS, HALF, View, estimates

ACQUIRE_RADIUS_M = 0.030
TRACK_RADIUS_M = 0.008
OPEN_RAD = 0.50
HOVER_M = 0.095
LIFT_M = 0.075
WRIST_SETTLE_S = 0.30
WRIST_FRAME_INTERVAL_S = 0.10
NEIGHBOR_RADIUS_M = 0.055
FINGER_SIDE_CLEARANCE_M = 0.010
UP = np.array([0.0, 0.0, 1.0])
# The URDF frame is on the fixed finger. This point sits between the jaws
# at cube width, 5 mm behind the end of the fingers.
PINCH_POINT = np.array([-0.015, 0.0, -0.005])


@dataclass
class PickupTrack:
    color: str
    label: str
    overhead: np.ndarray
    wrist_fits: list[np.ndarray] = field(default_factory=list)
    front_view: View | None = None

    @property
    def estimate(self):
        if not self.wrist_fits:
            return self.overhead
        fits = np.asarray(self.wrist_fits)
        # A flat cube has the same silhouette after any 90° turn.
        anchor = fits[0, 2]
        yaw = anchor + np.median(
            (fits[:, 2] - anchor + np.pi / 4) % (np.pi / 2) - np.pi / 4
        )
        return np.r_[np.median(fits[:, :2], axis=0), yaw]

    def refine(self, view):
        prior = self.estimate
        radius = TRACK_RADIUS_M if self.wrist_fits else ACQUIRE_RADIUS_M
        distance = None
        for hint in (None, prior):
            nearest = min(
                estimates(view, self.color, prior=hint),
                key=lambda fit: np.linalg.norm(fit[:2] - prior[:2]),
                default=None,
            )
            if nearest is None:
                continue
            offset = np.linalg.norm(nearest[:2] - prior[:2])
            if offset <= radius:
                self.wrist_fits.append(nearest)
                return f"XY {self.estimate[:2].round(4)} m"
            distance = offset if distance is None else min(distance, offset)
        if distance is None:
            return "no valid cube silhouette fit"
        return f"nearest cube fit {distance * 1000:.0f} mm away (limit {radius * 1000:.0f} mm)"


@dataclass
class Plan:
    start: np.ndarray
    approach: list[np.ndarray]
    lift: list[np.ndarray]
    tilt: float
    lift_tolerance_deg: float = 2.5


class PickupController:
    def __init__(self, backend, side, *, recover_motion=False):
        self.io = backend
        self.side = side
        self.retry = 0
        self.recover_motion = recover_motion
        geometry = backend.geometry[side]
        self.root = np.array(geometry["root"])
        self.root[:3, 3] += backend.base[side]
        self.mount = np.array(geometry["mount"])
        self.limits = np.array(geometry["limits"][:5]).T
        self.closed = geometry["limits"][5][0]
        self.ik = RobotKinematics(
            str(URDF), target_frame_name="gripper_frame_link", joint_names=NAMES
        )

    def joints_now(self):
        return self.io.read(self.side)[:5]

    def move(self, goal, *, tolerance_deg=0.8, step_rad=0.012):
        start = self.joints_now()
        steps = max(
            1, int(np.ceil(np.max(abs(goal - start)) / self.io.stride(step_rad)))
        )
        for q in np.linspace(start, goal, steps + 1)[1:]:
            self.io.step(self.side, q=q)
        for _ in range(self.io.hz * 2):
            self.io.step(self.side)
            if np.max(abs(self.joints_now() - goal)) < np.deg2rad(tolerance_deg):
                return True
        return False

    def set_jaw(self, angle):
        start = self.io.read(self.side)[5]
        for value in np.linspace(start, angle, round(self.io.hz * 0.24) + 1)[1:]:
            self.io.step(self.side, jaw=value)
        for _ in range(round(self.io.hz * 0.38)):
            self.io.step(self.side)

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
            errors = np.r_[
                (tip[:3, 3] - tip_goal) * 220,
                ray[1:] * (45 if hover else 100),
                min(0.0, ray[0] - 0.07) * 150,
            ]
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
            if (
                np.linalg.norm(tip[:3, 3] - tip_goal) < 0.015
                and ray[0] > 0.07
                and np.linalg.norm(ray[1:] / ray[0]) < 0.15
                and (roll is None or abs(fit.x[4] - roll) < np.deg2rad(6))
            ):
                candidates.append(fit)
        if candidates:
            return min(
                candidates,
                key=lambda fit: fit.cost + 0.01 * np.linalg.norm(fit.x - current),
            ).x
        return None

    def point_goal(self, xy, roll=None):
        """Aim from progressively shorter reaches along the target bearing."""
        base = self.root[:2, 3]
        delta = xy - base
        distance = np.linalg.norm(delta)
        direction = delta / max(distance, 1e-6)
        reach = min(0.235, max(0, distance - 0.035))
        for radius, height in (
            (reach, 0.090),
            (reach, 0.125),
            (reach - 0.035, 0.110),
            (reach - 0.070, 0.140),
        ):
            tip = np.r_[base + direction * max(radius, 0), height]
            goal = self.solve(xy, tip, roll=roll)
            if goal is not None:
                return goal
        return None

    def fk(self, q):
        return self.root @ self.ik.forward_kinematics(np.rad2deg(q))

    def target_in_base(self, fit):
        x, y, yaw = fit
        c, s = np.cos(yaw), np.sin(yaw)
        target = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, HALF], [0, 0, 0, 1]])
        return np.linalg.solve(self.root, target)

    def observe(self, track, label):
        self.io.hold(self.side, WRIST_SETTLE_S)
        count = len(track.wrist_fits)
        for frame in range(3):
            if frame:
                self.io.hold(self.side, WRIST_FRAME_INTERVAL_S)
            q = self.joints_now()
            view = self.io.view(self.side)
            view.pose = self.fk(q) @ self.mount
            result = track.refine(view)
            if len(track.wrist_fits) > count:
                break
        roll = np.rad2deg(self.joints_now()[4])
        print(f"  {label}: wrist roll {roll:.1f} deg, {result}")

    def pose_goal(self, point, advance, closing, seed, tilt_tolerance):
        def residual(q):
            pose = self.ik.forward_kinematics(np.rad2deg(q))
            return np.r_[
                320 * (pose[:3, :3] @ PINCH_POINT + pose[:3, 3] - point),
                4 * (pose[:3, 2] - advance),
                2 * (pose[:3, 0] - closing),
            ]

        fit = least_squares(
            residual, np.clip(seed, *self.limits), bounds=self.limits, max_nfev=65
        )
        pose = self.ik.forward_kinematics(np.rad2deg(fit.x))
        if (
            np.linalg.norm(residual(fit.x)[:3]) / 320 <= 0.0025
            and pose[:3, 2] @ advance >= np.cos(np.deg2rad(tilt_tolerance))
            and pose[:3, 0] @ closing >= np.cos(np.deg2rad(12))
        ):
            return fit.x
        return None

    def nearby_cubes(self, target, view):
        neighbors = []
        for color in COLORS:
            for fit in estimates(view, color):
                cube = self.target_in_base(fit)
                distance = np.linalg.norm(cube[:2, 3] - target[:2, 3])
                # Exclude the front-camera detection of the target itself.
                if HALF < distance < NEIGHBOR_RADIUS_M:
                    neighbors.append(cube)
        return neighbors

    def plans(self, target, mode, *, steep_first=False, lift_center=None, neighbors=()):
        cube_center = target[:3, 3]
        up = target[:3, 2]
        radial = cube_center - (cube_center @ up) * up
        radial /= np.linalg.norm(radial)
        current = self.joints_now()
        if mode == "safe":
            x_axis, y_axis = target[:3, 0], target[:3, 1]
            options = [(0, axis) for axis in (x_axis, y_axis, -x_axis, -y_axis)]
            if neighbors:
                def finger_clearance(option):
                    across_fingers = np.cross(up, option[1])
                    clearance = min(
                        abs((cube[:3, 3] - cube_center) @ across_fingers)
                        - HALF * np.sum(np.abs(across_fingers @ cube[:3, :2]))
                        for cube in neighbors
                    )
                    return min(clearance, FINGER_SIDE_CLEARANCE_M)

                # Keep the usual wrist-angle order when the jaws have room.
                options.sort(key=finger_clearance, reverse=True)
        else:
            # Roll the hand sideways with the camera mount above the fingers.
            sideways = np.cross(up, radial)
            alignment = np.max(np.abs(sideways @ target[:3, :2]))
            face_angle = np.arccos(np.clip(alignment, 0, 1))
            # Give the pads a steeper approach to a leading corner.
            tilts = (45, 55, 65) if steep_first else (65, 55, 45)
            if not steep_first and face_angle > np.deg2rad(39):
                tilts = (55, 65, 45)
            options = [(tilt, sideways) for tilt in tilts]

        # Change the wrist orientation or approach tilt on a full task retry.
        shift = self.retry % len(options)
        for tilt, closing in options[shift:] + options[:shift]:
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
            lift_offset = (LIFT_M if mode == "safe" else 0.090) * up
            approach_points = list(np.linspace(start_point, center, 7))
            if mode == "unsafe":
                raised = start_point + 0.07 * up
                approach_points = [
                    *np.linspace(raised, start_point, 6)[:-1],
                    *approach_points,
                ]
            if lift_center is None:
                lift_points = np.linspace(center, center + lift_offset, 7)[1:]
            else:
                offset = lift_center - cube_center
                offset -= (offset @ up) * up
                # Start retracting as the cube clears the table, then lift
                # vertically once it is over the center of the square.
                clearance = 0.020 * up
                waypoints = (
                    center,
                    center + clearance + 0.5 * offset,
                    center + clearance + offset,
                    center + lift_offset + offset,
                )
                lift_points = [
                    point
                    for start, end in zip(waypoints, waypoints[1:])
                    for point in np.linspace(start, end, 5)[1:]
                ]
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
                # The wrist can lag by about 3 degrees on the loaded long-reach path.
                yield Plan(
                    goals[0], goals[1:split], goals[split:], tilt,
                    lift_tolerance_deg=2.5 if lift_center is None else 4.0,
                )

    def scan_top(self, track, *, distance=0.10):
        """Keep the optical axis near vertical while taking rotated overhead views."""
        roll_center = None
        offsets = (0, 18, -18, 32, -32) if self.retry % 2 == 0 else (0, -32, 32, -18, 18)
        for offset in offsets:
            xy = track.estimate[:2]
            current = np.clip(self.joints_now(), *self.limits)
            roll = None if roll_center is None else roll_center + np.deg2rad(offset)

            def residual(q):
                tip = self.fk(q)
                eye = tip @ self.mount
                ray = eye[:3, :3].T @ (np.r_[xy, HALF] - eye[:3, 3])
                return np.r_[
                    300 * ray[1:],
                    8 * (eye[:3, 0] + UP),
                    150 * max(0.0, distance - ray[0]),
                    150 * max(0.0, 0.045 - tip[2, 3]),
                    0.0 if roll is None else 9 * (q[4] - roll),
                ]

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
        offsets = (0, 20, -20, 35, -35) if self.retry % 2 == 0 else (0, -35, 35, -20, 20)
        for offset in offsets:
            roll = None if roll_center is None else roll_center + np.deg2rad(offset)
            goal = self.point_goal(track.estimate[:2], roll=roll)
            if goal is None or not self.move(goal):
                continue
            if roll_center is None:
                roll_center = self.joints_now()[4]
            self.observe(track, "side camera")

    def follow(self, goals, *, tolerance_deg, step_rad=0.012, attempts=1):
        previous = self.joints_now()
        if self.recover_motion:
            attempts = max(attempts, 4)
        for i, goal in enumerate(goals):
            for attempt in range(attempts):
                stride = step_rad / (1 + attempt) if self.recover_motion else step_rad
                if self.move(goal, tolerance_deg=tolerance_deg, step_rad=stride):
                    break
                if attempt + 1 < attempts:
                    print(f"  waypoint {i} did not settle; retrying")
                    if self.recover_motion and attempt < 2:
                        self.move(previous, tolerance_deg=2.5, step_rad=stride)
            else:
                error = np.rad2deg(self.joints_now() - goal)
                print(
                    f"  waypoint {i} error {error.round(1)} deg, "
                    f"tip {self.fk(self.joints_now())[:3, 3].round(3)} m"
                )
                return False
            previous = goal
        return True


def refine_target(arm, track, mode):
    scan_mode = mode
    if mode in ("auto", "steep_side"):
        coarse = arm.target_in_base(track.overhead)
        scan_mode = (
            "safe" if next(arm.plans(coarse, "safe"), None) is not None else "unsafe"
        )
    scan = arm.scan_top if scan_mode == "safe" else arm.scan_side
    scan(track)
    if len(track.wrist_fits) < 2:
        # Back the camera away to fit a larger tabletop patch in the image.
        arm.scan_top(track, distance=0.20)
    if len(track.wrist_fits) < 2 and scan_mode == "safe":
        arm.scan_side(track)
    if len(track.wrist_fits) < 2:
        # A closer view gives the cube more pixels after the wide scan.
        arm.scan_top(track, distance=0.14)
    if len(track.wrist_fits) < 2:
        return scan_mode, None

    target = arm.target_in_base(track.estimate)
    print(f"  locked wrist target in robot base: XYZ {target[:3, 3].round(4)} m")
    return scan_mode, target


def execute_grasp(arm, plan, mode):
    print(f"  approach {plan.tilt:.0f} deg from vertical")
    if not arm.follow([plan.start], tolerance_deg=2.5 if arm.recover_motion else 1.5):
        return "pregrasp motion did not settle"
    arm.set_jaw(OPEN_RAD if mode == "safe" else 0.56)
    if not arm.follow(plan.approach, tolerance_deg=2.5):
        return "approach motion did not settle"
    arm.set_jaw(arm.closed)
    if not arm.follow(plan.lift, tolerance_deg=plan.lift_tolerance_deg, step_rad=0.0015):
        return "lift motion did not settle"
    return None
