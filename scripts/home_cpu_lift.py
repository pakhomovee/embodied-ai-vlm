"""Classical red-cube Lift policy for the calibrated home_right station."""

import time
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache

import cv2 as cv
import numpy as np

from console.mt06_b import calibrate as calibration
from console.mt06_b import stationary as front
from scripts import lift_reset_path
from scripts.lift_reset_path import jaws, transform
from scripts.mt06_grasp_lift import HoldComplete


# Root translation in the policy table frame, shared by FK and mesh checks
# for one policy callback. Home uses the nominal right-arm base.
ROOT_SHIFT_MM = ContextVar("cpu_root_shift_mm", default=(0., 0., 0.))


def gripper(q):
    pose = lift_reset_path.gripper(q)
    pose[:3, 3] += ROOT_SHIFT_MM.get()
    return pose


def heights(q):
    return np.asarray(lift_reset_path.heights(q)) + ROOT_SHIFT_MM.get()[2]


@dataclass
class DummyPolicyConfig:
    policy_type: str


CUBE_MM = 29.0
STACK_GAP_MM = 3.5
STACK_PICK_HEIGHT = 15.0
STACK_PROMPT = "stack the red cube on the green cube"


def cube_pose(rgb, camera_center, color="red"):
    """Fit the convex silhouette of a 29 mm cube through the home plane warp."""
    red, green, blue = cv.split(rgb.astype(np.int16))
    channel, other = (red, green) if color == "red" else (green, red)
    # The green cube has dark side faces in the home iPhone feed.
    floor, contrast, fraction = (30, 12, 0.20) if color == "green" else (65, 35, 0.34)
    mask = (
        (channel > floor)
        & (channel - np.maximum(other, blue) > np.maximum(contrast, channel * fraction))
    ).astype(np.uint8)
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    matches = []
    for contour in contours:
        if cv.contourArea(contour) < 100:
            continue
        uv = cv.convexHull(contour).reshape(-1, 2)
        xy = front.single_front_points(uv)[:, :2].astype(np.float32)
        center, dims, _ = cv.minAreaRect(xy)
        if not (
            min(dims) > 20
            and max(dims) < 56
            and np.all(
                np.abs(
                    center - (calibration.checker_center("right") - front.HOME_ORIGIN[:2])
                )
                < [83, 84]
            )
        ):
            continue
        area = cv.contourArea(xy)
        if area < 550:
            continue
        corners = np.array([[-1, -1], [-1, 1], [1, 1], [1, -1]]) * 14.5

        def score(x, y, angle):
            rad = np.deg2rad(angle)
            mat = np.array([[np.cos(rad), np.sin(rad)], [-np.sin(rad), np.cos(rad)]])
            face = corners @ mat + [x, y]
            rays = face - camera_center[:2]
            outline = cv.convexHull(
                np.vstack(
                    [
                        camera_center[:2]
                        + rays * ((15 - camera_center[2]) / (z - camera_center[2]))
                        for z in (0, 29)
                    ]
                ).astype(np.float32)
            )
            overlap = cv.intersectConvexConvex(xy, outline)[0]
            return overlap / (area + cv.contourArea(outline) - overlap)

        best = (0.0, *center, 0)
        for shifts, angles in [
            (range(-6, 7, 3), range(0, 90, 10)),
            (range(-2, 3), range(-8, 9, 2)),
        ]:
            _, x, y, yaw = best
            best = max(
                (score(x + i, y + j, yaw + k), x + i, y + j, yaw + k)
                for i in shifts
                for j in shifts
                for k in angles
            )
        if best[0] >= 0.78:
            matches.append(best)
    if len(matches) != 1:
        raise ValueError(
            f"Show one unobstructed {color} 29 mm cube inside the taped opening."
        )
    return matches[0]


@cache
def tip_geometry():
    fixed, moving, pivot, axis, limits = jaws()
    tips = []
    for mesh, dim in ((fixed, 2), (moving, 1)):
        end = mesh[mesh[:, dim] < mesh[:, dim].min() + 5]
        tips.append((end.max(0) + end.min(0)) / 2)
    return *tips, pivot, axis, limits


def tool_pose(q):
    fixed, moving, pivot, axis, limits = tip_geometry()
    angle = np.interp(q[5], [0, 100], limits)
    other = (
        pivot @ transform(cv.Rodrigues(axis * angle)[0], [0, 0, 0]) @ np.r_[moving, 1.0]
    )
    wrist = gripper(q)
    midpoint = wrist @ np.r_[(fixed + other[:3]) / 2, 1.0]
    line = wrist[:3, :3] @ (other[:3] - fixed)
    return midpoint[:3], np.degrees(np.arctan2(line[1], line[0]))


def solve(seed, xyz, yaw, opening, limits, pitch=90.0):
    q = seed.copy()
    q[5] = opening

    def error(p):
        mid, angle = tool_pose(p)
        return np.r_[xyz - mid, (yaw - angle + 90) % 180 - 90, pitch - p[1:4].sum()]

    for _ in range(90):
        e = error(q)
        if np.max(abs(e)) < 0.35:
            if min(heights(q)) < 1:
                break
            return q
        jac = np.column_stack(
            [(error(q + dq) - e) / 0.05 for dq in np.eye(6)[:5] * 0.05]
        )
        delta = np.linalg.lstsq(jac, -e, rcond=1e-4)[0]
        q[:5] = np.clip(q[:5] + delta / max(1, np.max(abs(delta)) / 5), *limits)
    raise ValueError("No reachable vertical grasp for this cube pose.")


# Relative angles (pan, shoulder, elbow, wrist) sampled from the first
# hand-guided outward stroke, manual-lift-demo-01.csv, 9.02–10.30 s.
# End while the hand is still high; the grasp planner owns the descent.
DEMO_STROKE = np.array(
    [
        [0.3, 0.2, -6.8, -0.2],
        [0.3, 0.5, -12.1, -0.1],
        [0.3, 5.5, -19.1, -0.1],
        [0.4, 14.3, -24.2, -0.1],
        [0.7, 25.6, -33.1, -0.1],
        [4.2, 32.7, -38.4, 0.0],
        [11.4, 44.5, -44.2, 0.0],
        [16.8, 51.9, -47.3, 0.0],
        [23.0, 61.8, -50.3, 0.1],
    ]
)


def sweep_clear(start, end, cube):
    """Sample both complete jaw meshes, enclosing low geometry conservatively."""
    fixed, moving, pivot, axis, stops = jaws()
    samples = max(2, 1 + int(np.ceil(np.max(abs(end - start)))))
    for q in np.linspace(start, end, samples):
        wrist = gripper(q)
        joint = pivot @ transform(
            cv.Rodrigues(axis * np.interp(q[5], [0, 100], stops))[0], [0, 0, 0]
        )
        for mesh, pose in ((fixed, wrist), (moving, wrist @ joint)):
            points = np.einsum("ij,kj->ki", pose[:3, :3], mesh) + pose[:3, 3]
            bottom = points[:, 2].min()
            if bottom < 1:
                return False
            if bottom <= 35:
                xy = points[:, :2]
                if np.linalg.norm(np.clip(cube, xy.min(0), xy.max(0)) - cube) < 26:
                    # High parts of the camera bracket can overlap the cube in XY.
                    # A separating plane must clear every vertex, including low fingers.
                    direction = xy[points[:, 2].argmin()] - cube
                    direction /= max(np.linalg.norm(direction), 1e-8)
                    along = np.einsum("ij,j->i", xy - cube, direction)
                    if not any(
                        (along + slope * (points[:, 2] - 35)).min() > 26
                        for slope in (0.0, 0.5, 1.0, 2.0, 4.0)
                    ):
                        return False
    return True


def demonstrated_departure(q, cube, limits, clearance, above, obstacles=()):
    # Pan rotates clockwise about the first URDF joint. Select the smallest
    # transfer from the recorded high pose to the cube among clear candidates.
    candidates = []
    for pan in sorted(range(-30, 31, 2), key=abs):
        stroke = np.tile(q, (len(DEMO_STROKE), 1))
        stroke[:, 1:4] += DEMO_STROKE[:, 1:4]
        stroke[:, 0] += pan * DEMO_STROKE[:, 0] / DEMO_STROKE[-1, 0]
        if np.any(stroke[:, :5] < limits[0]) or np.any(stroke[:, :5] > limits[1]):
            continue
        endpoint = tool_pose(stroke[-1])[0]
        distance = np.linalg.norm(endpoint[:2] - cube)
        if endpoint[2] < clearance:
            continue
        candidates.append((distance, stroke))
        # Defer the expensive sweep until candidates have been ranked.
    for _, stroke in sorted(candidates, key=lambda item: item[0]):
        route = [q, *stroke, above]
        if all(
            sweep_clear(a, b, block)
            for a, b in zip(route, route[1:])
            for block in (cube, *obstacles)
        ):
            return [("demonstrated departure", point) for point in stroke]
    raise ValueError(
        "No clear demonstrated route to this cube from the measured start."
    )


class DummyPolicy:
    def __init__(self, config):
        self.plan = []
        self.phase = 0
        self.since = None
        self.phase_start = None

    def initialize(self, rgb, q, *, stack=False):
        quality, x, y, yaw = cube_pose(rgb, self.camera_center)
        obstacles = []
        if stack:
            _, gx, gy, green_yaw = cube_pose(rgb, self.camera_center, "green")
            obstacles.append(np.array([gx, gy]))
            self.stack_source = np.array([x, y, CUBE_MM / 2])
            self.stack_goal = np.array([gx, gy, CUBE_MM * 1.5 + STACK_GAP_MM])
            self.source_yaw = np.deg2rad(yaw)
        start, current = tool_pose(q)
        yaw = current + (yaw - current + 45) % 90 - 45
        seed = q.copy()
        path = []
        clearance = max(65.0, start[2])
        contact = 17.0  # Jaw geometry at typical cube contact, in % travel.
        squeeze = 10.0  # Maintain a position preload against the cube.

        def waypoint(name, xyz, axis, geometry, command, pitch=90.0):
            nonlocal seed
            previous = seed
            try:
                seed = solve(previous, xyz, axis, geometry, self.limits, pitch)
            except ValueError as exc:
                raise ValueError(
                    f"{name} waypoint unreachable at {np.round(xyz, 1)} mm, pitch {pitch:.1f} degrees."
                ) from exc
            seed[5] = command
            samples = max(2, int(np.ceil(np.max(abs(seed - previous)) / 2)) + 1)
            if any(
                min(heights(point)) < 1
                for point in np.linspace(previous, seed, samples)
            ):
                raise ValueError(
                    f"Planned {name} path intersects the modeled tabletop."
                )
            if name in ("descend", "grip", "lift") and any(
                not sweep_clear(previous, seed, block) for block in obstacles
            ):
                raise ValueError("Green cube obstructs the planned red pickup.")
            path.append((name, seed.copy()))

        above = solve(q, np.array([x, y, clearance]), yaw, 46, self.limits)
        path.extend(
            demonstrated_departure(
                q, np.array([x, y]), self.limits, clearance, above, obstacles
            )
        )
        self.departure_clearance = clearance
        self.departure_end = len(path) - 1
        seed = above
        path.append(("above", above.copy()))
        print(
            f"Demonstrated departure: cube-directed pan {path[-2][1][0] - q[0]:+.1f} degrees",
            flush=True,
        )
        for z in np.linspace(clearance, 15.0, int(np.ceil((clearance - 15) / 7)) + 1)[
            1:
        ]:
            waypoint("descend", [x, y, z], yaw, 46, 46)
        waypoint("grip", [x, y, 15], yaw, contact, squeeze)
        # Keep the first 20 mm vertical, then tilt gradually to stay within wrist travel.
        for z in np.arange(25.0, 136.0, 10.0):
            pitch = 90.0 - 38.0 * np.clip((z - 35.0) / 100.0, 0.0, 1.0)
            waypoint("lift", [x, y, z], yaw, contact, squeeze, pitch)
        path.append(("hold", seed.copy()))
        if stack:
            # Align the carried faces modulo the square's quarter-turn symmetry.
            place_axis = yaw + (green_yaw - yaw + 45) % 90 - 45
            self.place_axis = place_axis
            for t in np.linspace(0, 1, 7)[1:]:
                # Interpolate yaw on the shortest equivalent arc.
                waypoint(
                    "transfer",
                    [x + (gx - x) * t, y + (gy - y) * t, 135],
                    yaw + (place_axis - yaw) * t,
                    contact,
                    squeeze,
                    52,
                )
            hover_z = STACK_PICK_HEIGHT + CUBE_MM + STACK_GAP_MM
            for z in np.linspace(135, hover_z, 12)[1:]:
                pitch = 90.0 - 38.0 * np.clip((z - hover_z) / (135.0 - hover_z), 0, 1)
                waypoint("place", [gx, gy, z], place_axis, contact, squeeze, pitch)
            path.append(("hover", seed.copy()))
        release = seed.copy()
        release[5] = 46.0
        path.append(("release", release))
        if stack:
            seed = release.copy()
            open_mid, open_axis = tool_pose(seed)
            for dz in (10.0, 20.0, 30.0, 40.0):
                waypoint(
                    "withdraw",
                    open_mid + [0, 0, dz],
                    open_axis,
                    46,
                    46,
                    90.0 - 0.4 * dz,
                )
        # Precompute bounded vertical overtravel along the same XY line. An
        # unreachable extension must never invalidate a reachable nominal lift.
        self.upward_lead = {}
        for i, (name, goal) in enumerate(path):
            departure = i == self.departure_end
            if not departure and name not in ("lift", "hold"):
                continue
            geometry = goal.copy()
            if not departure:
                geometry[5] = contact
            mid, axis = tool_pose(geometry)
            for extra in (9.0, 6.0, 3.0):
                try:
                    high = solve(
                        geometry,
                        mid + [0, 0, extra],
                        axis,
                        geometry[5],
                        self.limits,
                        geometry[1:4].sum(),
                    )
                except ValueError:
                    continue
                if departure and not (
                    sweep_clear(goal, high, np.array([x, y]))
                    and sweep_clear(high, above, np.array([x, y]))
                    and all(
                        sweep_clear(goal, high, b) and sweep_clear(high, above, b)
                        for b in obstacles
                    )
                ):
                    continue
                self.upward_lead[i] = (extra, high[:5] - goal[:5])
                break
        self.height_trim = 0.0
        self.last_tick = None
        self.command = q.copy()
        self.plan = path
        print(
            f"CPU Lift: cube at ({x:.1f}, {y:.1f}) mm, grasp axis {yaw % 180:.1f} degrees, silhouette IoU {quality:.2f}",
            flush=True,
        )

    def get_action(self, observation):
        if observation["prompt"] not in ("lift the cube", STACK_PROMPT):
            raise ValueError("Expected home Lift or Stack")
        q = np.asarray(observation["state"]["right_arm"], float)
        if not self.plan:
            self.initialize(
                observation["images"]["front"],
                q,
                stack=observation["prompt"] == STACK_PROMPT,
            )
        name, goal = self.plan[self.phase]
        now = time.monotonic()
        dt = 0.0 if self.last_tick is None else min(0.1, max(0.0, now - self.last_tick))
        self.last_tick = now
        target = goal.copy()
        intermediate = (
            self.phase + 1 < len(self.plan) and self.plan[self.phase + 1][0] == name
        )
        if self.phase in self.upward_lead and not intermediate:
            extra, direction = self.upward_lead[self.phase]
            actual_z = tool_pose(q)[0][2]
            expected_z = tool_pose(np.r_[goal[:5], q[5]])[0][2]
            # Compensate residual height error only once the nominal joint
            # target is nearby. Arrival is always judged against the original goal.
            if self.phase == self.departure_end:
                # Trim only at the end of the demonstrated stroke. Keep the
                # correction while verifying clearance, including the dwell.
                near = np.max(abs(target[:5] - q[:5])) < 5
                if near and actual_z < self.departure_clearance:
                    rate = min(5.0, self.departure_clearance + 2.0 - actual_z)
                    self.height_trim = min(extra, self.height_trim + rate * dt)
            elif np.max(abs(goal[:5] - q[:5])) < 5:
                rate = np.clip(expected_z - actual_z, -5.0, 5.0)
                self.height_trim = np.clip(self.height_trim + rate * dt, 0.0, extra)
            target[:5] += direction * min(1.0, self.height_trim / extra)
        else:
            self.height_trim = 0.0
        if name == "hover":
            # Use the red cube's offset from the wrist at pickup. The release
            # estimate assumes rigid contact from that instant until opening.
            wrist = gripper(q)
            center = wrist[:3, :3] @ self.local_center + wrist[:3, 3]
            axes = wrist[:3, :3] @ self.local_axes
            gap = center[2] - CUBE_MM / 2 * np.abs(axes[2]).sum() - CUBE_MM
            level = axes[2, 2] >= np.cos(np.deg2rad(2.0))
            xy_error = self.stack_goal[:2] - center[:2]
            hover_ok = level and np.linalg.norm(xy_error) <= 3 and 3.0 <= gap <= 4.0
            if not hover_ok:
                delta = np.r_[xy_error, STACK_GAP_MM - gap]
                tool, axis = tool_pose(np.r_[q[:5], 17.0])
                correction = solve(
                    np.r_[q[:5], 17.0],
                    tool + delta,
                    self.place_axis,
                    17.0,
                    self.limits,
                    self.pick_pitch,
                )
                # Integral feedback corrects small steady servo tracking biases.
                self.hover_trim = np.clip(
                    self.hover_trim + (correction[:5] - q[:5]) * dt * 3.0, -8.0, 8.0
                )
            target[:5] = np.clip(goal[:5] + self.hover_trim, *self.limits)
        if self.phase_start is None:
            self.phase_start = now
        if now - self.phase_start > 15:
            raise RuntimeError(
                f"CPU Lift timed out during {name}; measured {q.round(1)}, goal {goal.round(1)}."
            )
        # Interpolate each segment at a fixed joint speed, independent of how
        # closely the encoders settle at individual path samples. Cap the time
        # step and per-update travel when the camera or console drops a tick.
        speed = 100.0 if name == "lift" else 72.0
        step_limit = np.minimum(
            np.array([speed] * 5 + [180.0]) * dt,
            [4.5 if name == "lift" else 3.0] * 5 + [8.0],
        )
        travel = target - self.command
        if dt > 0:
            fraction = 1.0 / max(1.0, np.max(abs(travel) / step_limit))
            proposed = self.command + travel * fraction
            # A stalled joint must not accumulate a large sequence of future commands.
            if not intermediate or np.max(abs(proposed[:5] - q[:5])) <= 12.0:
                self.command = proposed

        reached = np.max(abs(self.command - target)) < 0.001
        if self.phase == self.departure_end:
            reached &= tool_pose(q)[0][2] >= self.departure_clearance
        if name in ("above", "descend") and not intermediate:
            actual, _ = tool_pose(q)
            expected, _ = tool_pose(np.r_[goal[:5], q[5]])
            reached &= np.linalg.norm(actual - expected) < (
                8.0 if name == "above" else 5.0
            )
        if name in ("lift", "hold") and not intermediate:
            actual, _ = tool_pose(q)
            expected, _ = tool_pose(np.r_[goal[:5], q[5]])
            reached &= (
                np.linalg.norm(actual[:2] - expected[:2]) <= 15.0
                and abs(actual[2] - expected[2]) <= 6.0
            )
        if name == "grip":
            reached &= np.max(abs(q[:5] - goal[:5])) < 2.5
        if name == "release":
            reached &= abs(q[5] - goal[5]) < 4
        if name in ("above", "descend") and not intermediate:
            reached &= abs(q[5] - goal[5]) < 4
        if name in ("transfer", "place", "withdraw") and not intermediate:
            actual, _ = tool_pose(q)
            expected, _ = tool_pose(np.r_[goal[:5], q[5]])
            reached &= np.linalg.norm(actual - expected) <= 5.0
        if name == "hover":
            reached &= hover_ok
        if name in ("grip", "lift", "hold", "transfer", "place", "hover"):
            reached &= q[5] < 26
        if reached:
            if self.since is None:
                self.since = now
            dwell = (
                3
                if name == "hold"
                else (0.7 if name == "grip" else (0 if intermediate else 0.12))
            )
            if now - self.since >= dwell:
                if name == "grip" and observation["prompt"] == STACK_PROMPT:
                    wrist = gripper(q)
                    self.local_center = wrist[:3, :3].T @ (
                        self.stack_source - wrist[:3, 3]
                    )
                    self.local_axes = (
                        wrist[:3, :3].T
                        @ cv.Rodrigues(np.array([0.0, 0.0, self.source_yaw]))[0]
                    )
                    self.pick_pitch = q[1:4].sum()
                    self.hover_trim = np.zeros(5)
                if self.phase == len(self.plan) - 1:
                    raise HoldComplete()
                if self.plan[self.phase + 1][0] == "release":
                    self.plan[self.phase + 1][1][:5] = self.command[:5]
                self.phase_start = now
                self.phase += 1
                self.since = None
                if self.plan[self.phase][0] != name:
                    print("CPU Lift:", self.plan[self.phase][0], flush=True)
        else:
            self.since = None
        return self.command.copy()
