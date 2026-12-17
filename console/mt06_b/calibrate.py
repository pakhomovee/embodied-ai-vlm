"""SO-101 calibration for the TA v2 console. Run from mt06_b/.

Print target.pdf flat on A4. Measure the printed 100 mm bar in millimetres.
Keep the front camera fixed across both checks. Confirm recording permission,
home clearance and the stop procedure with the TA. See CALIBRATION.md.

1. With no sheet or cubes, capture the standard square. Check readiness only.

    export SO101_CALIB_DIR="$HOME/ta-calibration"
    SO101_SQUARE=right python ../robot_console/scripts/robot_console.py calibrate.py --no-normalized

Inspect square.png in the printed folder. Close the console. Center the printed
grid over the square. Point the SHORT edge with two black end squares toward
the bases. Leave the margins intact. The sheet can cover all of the tape.

2. Replace BEFORE with that folder and 97.5 with the measured ruler length.

    export SO101_SQUARE_REFERENCE=BEFORE
    export SO101_CHECKER_MM=97.5
    python ../robot_console/scripts/robot_console.py calibrate.py --no-normalized

Check readiness. Inspect square_overlay.png and overlay.png. Stop here for
front-only calibration. For a supervised nine-pose scan, close and relaunch:

    SO101_SCAN=right python ../robot_console/scripts/robot_console.py calibrate.py --no-normalized

Check readiness before Run policy. Keep clear. Esc stops new commands, but
torque may remain on. Repeat for independent verification. For Sort left,
repeat both checks with a left reference and SO101_SCAN=left.

3. Use Run folders containing pose-01 through pose-09. Omit --verify for one run.

    python calibrate.py fit-wrist RUN --verify REPEAT
    python calibrate.py export-policy RUN --wrist RUN --output aligned.npz

Omit --wrist for a front-only profile. See CALIBRATION.md for the opt-in
evaluation command, accuracy limits and legacy full-tape and ArUco modes.
"""

import argparse
import json
import os
import shutil
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np

if __package__:
    from .arm_limits import LIMITS
else:
    # The TA console imports this file by path without adding its directory
    # to sys.path. Load the bundled sibling in that case, also for the CLI.
    import runpy
    LIMITS = runpy.run_path(str(Path(__file__).with_name("arm_limits.py")))["LIMITS"]

TA_SCAN = LIMITS.ta_scan
FRONT = LIMITS.front
WRIST_LIMITS = LIMITS.wrist

# Calibration reference from Stanley's commit 76546f6. Keep these constants
# paired with its projection functions, independently of simulator changes.
# Coordinates in mm from the near right working-area corner, +x away, +y left.
FOCAL = np.array([559.98, 564.27])
PRINCIPAL = np.array([328.50, 261.70])
DISTORTION = [-0.58034, 0.27435, -0.00190, -0.00827, 0.04714]
REFERENCE = {
    "single": ([253.56, 319.32, 381.78], [0.02892871625, 0.73391909933, -0.04066577578, -0.6774010479]),
    "sort_B": ([257.93, 303.48, 382.34], [0.01112167935, 0.72128145793, -0.01440388991, -0.69240298573]),
}
# SAPIEN camera (forward, left, up) to OpenCV (right, down, forward).
CV_FROM_SIM = np.array([[0, -1., 0], [0, 0, -1.], [1., 0, 0]])
# Tape centerlines in configs/setup/track1.yaml and simulator/setup.py.
BARS = (159, 341)
RAILS = (29, 213, 387, 571)
GRID = np.array([(x, y, 0.) for x in BARS for y in RAILS])
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def reference_pose(view):
    center, quat = REFERENCE[view]
    axis = np.array(quat[1:])
    return np.r_[center, axis * (2 * np.arccos(quat[0]) / np.linalg.norm(axis))]


def rotation(pose):
    """Rotation from world to OpenCV axes. Pose stores camera-to-world rotvec."""
    return CV_FROM_SIM @ cv2.Rodrigues(pose[3:])[0].T


def camera_settings(pose):
    angle = np.linalg.norm(pose[3:])
    quat = np.r_[np.cos(angle / 2), pose[3:] * np.sin(angle / 2) / angle]
    return {
        "front_from_near_m": pose[0] / 1000,
        "front_from_left_m": (600 - pose[1]) / 1000,
        "front_height_m": pose[2] / 1000,
        "front_orientation_wxyz": quat.tolist(),
    }


# Tangent extension from the calibration reference. Plain OpenCV distortion
# diverges from the training projection at the far edges of the workspace.
def radial(r):
    k1, k2, _, _, k3 = DISTORTION
    a = np.minimum(r, .70)
    z = .70**2
    slope = 1 + z * (3*k1 + z * (5*k2 + z * 7*k3))
    return a * (1 + a**2 * (k1 + a**2 * (k2 + a**2 * k3))) + (r-a) * slope


def tangential(x, y):
    p1, p2 = DISTORTION[2:4]
    return np.column_stack((2*p1*x*y + p2*(3*x*x + y*y), p1*(x*x + 3*y*y) + 2*p2*x*y))


def project(points, pose):
    xyz = np.einsum("ni,ji->nj", points - pose[:3], rotation(pose))
    xy = xyz[:, :2] / xyz[:, 2:]
    r = np.linalg.norm(xy, axis=1)
    scale = radial(r) / np.maximum(r, 1e-12)
    return PRINCIPAL + FOCAL * (xy * scale[:, None] + tangential(*xy.T))


def rays(pixels):
    uv = (pixels - PRINCIPAL) / FOCAL
    radii = np.linspace(0, 2, 4097)
    sensor = radial(radii)
    xy = uv
    for _ in range(8):
        ab = uv - tangential(*xy.T)
        r = np.linalg.norm(ab, axis=1)
        scale = np.interp(r, sensor, radii) / np.maximum(r, 1e-12)
        xy = ab * scale[:, None]
    return np.c_[xy, np.ones(len(xy))]


def intersect(directions, pose, z_mm=0):
    """Intersect camera rays with a horizontal plane in the station frame."""
    world = np.einsum("ni,ij->nj", directions, rotation(pose))
    return pose[:2] + world[:, :2] * ((z_mm - pose[2]) / world[:, 2:])


def stripe_centers(gray):
    """Scan across narrow dark runs. Intersections are too wide and drop out."""
    _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    batches = []
    for axis, rows in enumerate((mask.T, mask)):
        edges = np.diff(np.pad(rows[::4].astype(np.int16), ((0, 0), (1, 1))), axis=1)
        scan, start = np.where(edges == 1)
        _, end = np.where(edges == -1)
        width = end - start
        keep = (width >= 10) & (width <= 36) & (start > 0) & (end < rows.shape[1])
        pixels = np.column_stack((scan * 4, (start + end - 1) / 2))[keep]
        batches.append(pixels if axis == 0 else pixels[:, ::-1])
    return np.vstack(batches), np.repeat([0, 1], list(map(len, batches)))


def fit_front(rgb, prior):
    """Fit the two crossbars and two inner rails. Reserve every fourth scan."""
    pixels, axes = stripe_centers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if len(pixels) < 60:
        raise ValueError("Too few tape segments. Check the front feed and exposure.")
    directions = rays(pixels)
    rows = np.arange(len(pixels))
    held = pixels[rows, axes] % 16 == 0
    targets = np.array([*BARS, *RAILS[1:3]])
    xy = intersect(directions, prior)
    # Assign once using the prior. The same camera can move between sessions.
    lines = 2 * axes + (xy[rows, axes] > np.array([250, 300])[axes])
    valid = np.where(axes == 0, (xy[:, 1] > 10) & (xy[:, 1] < 590),
                     (xy[:, 0] > 0) & (xy[:, 0] < 360))

    def residual(p):
        return intersect(directions, p)[rows, axes] - targets[lines]

    pose = prior.copy()
    # Robust least squares in table mm with a shrinking outlier window.
    for window in (62, 45, 30, 18, 10, 7, 6, 6):
        err = residual(pose)
        use = valid & ~held & (np.abs(err) < window)
        if np.min(np.bincount(lines[use], minlength=4)) < 15:
            raise ValueError("Missing a crossbar or inner rail. Check framing and clear the tape.")
        step = np.array([.1, .1, .1, .0001, .0001, .0001])
        jac = np.column_stack([(residual(pose + d) - err) for d in np.diag(step)])
        delta = np.linalg.lstsq(jac[use], -err[use], rcond=None)[0] * step
        pose += delta
        if not (300 < pose[2] < 470 and np.linalg.norm(pose[:2] - prior[:2]) < 130
                and np.linalg.norm(pose[3:] - prior[3:]) < .45):
            raise ValueError("Implausible front pose. Verify camera orientation and station layout.")

    err = np.abs(residual(pose))
    for line in range(4):
        support = valid & (lines == line) & (err < 6)
        span = np.ptp(pixels[support, line // 2]) if support.any() else 0
        if span < (320 if line < 2 else 180) or np.count_nonzero(support & held) < 7:
            raise ValueError("Insufficient visible tape across the workspace. Check occlusion.")
    check = valid & held & (err < 14)
    p95 = float(np.percentile(err[check], 95))
    if p95 > 4:
        raise ValueError(f"Poor tape fit (p95 {p95:.1f} mm). Check for occlusion or glare.")
    return pose, {"held_out_stripes": int(check.sum()), "p95_mm": p95,
                  "median_mm": float(np.median(err[check]))}


def cube_estimates(rgb, pose):
    """Approximate 30 mm cube centers from silhouettes as in compare_ta_video."""
    r, g, b = cv2.split(rgb.astype(np.int16))
    colors = {"red": r - np.maximum(g, b) > 42, "green": g - np.maximum(r, b) > 26}
    found = {}
    for name, mask in colors.items():
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True):
            m = cv2.moments(contour)
            if not 400 <= m["m00"] <= 4200:
                continue
            uv = np.array([[m["m10"], m["m01"]]]) / m["m00"]
            xy = intersect(rays(uv), pose, z_mm=15)[0]
            if 150 < xy[0] < 350 and 20 < xy[1] < 580:
                found[name] = {"pixel": uv[0].tolist(), "xy_mm": xy.tolist()}
                break
    return found


def overlay(rgb, pose, cubes, *, board=False):
    image = rgb.copy()
    cyan = (0, 235, 255)

    def draw_line(start, end):
        points = project(np.linspace(start, end, 100), pose)
        cv2.polylines(image, [np.rint(points).astype(np.int32)], False, cyan, 2, cv2.LINE_AA)

    def label(text, x, y):
        for color, width in [((0, 0, 0), 4), ((255, 255, 255), 1)]:
            cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .5, color, width, cv2.LINE_AA)

    rails = (RAILS[-2:] if board == "left" else RAILS[:2]) if board else RAILS
    for x in BARS:
        draw_line([x, rails[0], 0], [x, rails[-1], 0])
    for y in rails:
        start = 0 if not board and y in RAILS[1:3] else BARS[0]
        draw_line([start, y, 0], [BARS[1], y, 0])
    label("RIGHT ARM", 12, 24)
    if board:
        label("Cyan = tape centers   |   Red crosses = projected checker corners", 12, 463)
    else:
        label("LEFT ARM", 545, 24)
        label("Cyan = fitted tape centers     +x away (down)     +y left (image right)", 12, 463)
    for i, (color, cube) in enumerate(cubes.items()):
        u, v = np.rint(cube["pixel"]).astype(int)
        cv2.drawMarker(image, (u, v), (255, 230, 0), cv2.MARKER_CROSS, 18, 2)
        x, y = cube["xy_mm"]
        label(f"{color} ~ ({x:.0f}, {y:.0f}) mm", 12 + i * 230, 435)
    return image


def save_rgb(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not write {path}")


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def calibrate(folder, rgb, task, board_mm=None, *, checker=None, reference=None, side="right"):
    view = "sort_B" if task == "sort" else "single"
    prior = reference_pose(view)
    if checker is not None:
        provisional, quality = fit_checker(rgb, prior, side, checker)
        pose = register_square(folder, reference, task, side, provisional, quality)
        source = "checker"
    elif board_mm is None:
        pose, quality = fit_front(rgb, prior)
        source = "tape"
    else:
        pose, quality = fit_right_board(rgb, prior, board_mm)
        source = "board"
    cubes = cube_estimates(rgb, pose)
    preview = overlay(rgb, pose, cubes, board=side if source != "tape" else None)
    if source == "checker":
        xy = checker_world(quality)
        for pixel in project(np.c_[xy, np.zeros(len(xy))], pose):
            cv2.drawMarker(preview, tuple(np.rint(pixel).astype(int)), (255, 60, 70), cv2.MARKER_CROSS, 7, 1)
    save_rgb(folder / "overlay.png", preview)
    change = np.linalg.norm(project(GRID, pose) - project(GRID, prior), axis=1)
    result = {
        "task": task,
        "reference": view,
        "lens": {"model": "track1-tangent-v1", "focal_px": FOCAL.tolist(),
                 "principal_px": PRINCIPAL.tolist(), "distortion": DISTORTION},
        "table_frame": "near right corner, x away from followers, y left, z up",
        "world_to_cv_rotation": rotation(pose).tolist(),
        "camera_center_mm": pose[:3].tolist(),
        "setup": {"cameras": camera_settings(pose)},
        "front_source": source,
        f"{source}_fit": quality,
        "max_grid_shift_from_reference_px": float(change.max()),
        "approximate_cube_centers": cubes,
    }
    save_json(folder / "calibration.json", result)
    print(f"{source.title()} fit p95 {quality['p95_mm']:.2f} mm. Max grid shift from {view} "
          f"{change.max():.1f} px. Inspect overlay.png before use.", flush=True)
    return pose


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


# Console degree homes, not the normalized demonstration coordinates.
HOMES = {
    "lift": [[8.16, -89.46, 88.48, 71.62, 7.98, 22.41]],
    "stack": [[3.14, -93.87, 92.35, 71.37, 3.92, 22.72]],
    "sort": [[-4.34, -93.55, 91.68, 70.69, -2.18, 14.37],
             [8.83, -87.42, 89.96, 70.31, 3.60, 22.48]],
}
# One arm at a time, jaw fixed. The elbow moves first on the way out and
# last on return. Each row is a view, never sent as a single step.
VIEWS = np.array([
    [0, -78, 71, 72, 0],
    [-7, -72, 69, 77, -15],
    [-10, -66, 64, 69, -6],
    [-7, -58, 58, 72, 10],
    [-2, -50, 52, 77, 15],
    [5, -55, 55, 77, 0],
    [4, -65, 64, 76, -10],
    [0, -70, 68, 70, -5],
    [-5, -76, 70, 75, 8],
], dtype=float)


class Trajectory:
    """Shared TA interpolation, tracking, deadlines and settling. No hardware I/O."""

    feedback_paced = True

    def start_path(self, state, path, now):
        self.path = path
        self.target = state.astype(float)
        self.lead_budget = np.minimum(
            TA_SCAN.capture_deg, np.asarray(TA_SCAN.tracking[:5]) - TA_SCAN.step_deg
        )
        if np.any(self.lead_budget <= 0):
            raise ValueError("TA scan step must be smaller than every angular tracking bound.")
        self.check_height(self.target)
        self.stage = 0
        self.start = self.last = now
        self.waiting_since = None
        self.paced_updates = 0
        self.still_since = None
        self.at_target = None

    def check_height(self, state):
        # Approximate near-closed fingertip envelope from the TA meshes.
        # A sanity check under the demo model, not collision detection.
        p, r = gripper_pose(state[self.index], self.side, self.model)
        x, y, z = r[2]
        lower = p[2] + min(-19*x, 30*x) - 8*abs(y) - 106*abs(z)
        if lower < TA_SCAN.clearance_mm:
            raise RuntimeError("Low estimated fingertip clearance. Stop and check the setup with the TA.")

    def step(self, measured, images, now):
        if measured.shape != self.target.shape or not np.isfinite(measured).all():
            raise RuntimeError("Invalid measured arm state")
        elapsed = now - self.last
        self.last = now
        self.check_height(measured)
        error = np.abs(measured - self.target)
        if self.feedback_paced and np.any(error > TA_SCAN.tracking):
            arm, joint = np.unravel_index(np.argmax(error / TA_SCAN.tracking), error.shape)
            side = "right" if arm == len(error) - 1 else "left"
            raise RuntimeError(f"Scan stopped. Excessive joint tracking error. {side} {JOINTS[joint]} "
                               f"measured {measured[arm, joint]:.2f}, requested {self.target[arm, joint]:.2f}.")
        if self.stage == len(self.path):
            return self.target.ravel().copy()
        if elapsed > TA_SCAN.gap_s or now - self.start > TA_SCAN.timeout_s:
            raise RuntimeError("Scan stopped. Timing gap or insufficient time to finish.")
        current = self.target[self.index, :5]
        delta = self.path[self.stage] - current
        distance = np.max(np.abs(delta))
        if distance > 1e-6:
            # Common interpolation fraction preserves the planned joint path.
            fraction = min(1., TA_SCAN.step_deg / distance, TA_SCAN.speed_deg_s * elapsed / distance)
            paced = fraction
            if self.feedback_paced:
                paced = self.pace_step(current, measured, delta, distance, fraction, now)
                if paced == 0:
                    return self.target.ravel().copy()
            proposed = self.target.copy()
            proposed[self.index, :5] += delta * paced
            self.check_height(proposed)
            self.target = proposed
        else:
            if self.at_target is None:
                self.at_target = now
            if self.ready_to_capture(measured, error, now):
                if 1 <= self.stage <= len(VIEWS):
                    self.capture_view(measured, images, now)
                self.stage += 1
                self.at_target = self.still_since = None
                if self.stage == len(self.path):
                    self.finished()
        return self.target.ravel().copy()

    def pace_step(self, current, measured, delta, distance, fraction, now):
        # Limit lead along the path. A joint already ahead of its target
        # can still be approached. Never catch up by skipping a waypoint.
        lead = (current - measured[self.index, :5]) * np.sign(delta)
        moving = np.abs(delta) > 1e-6
        available = (self.lead_budget[moving] - lead[moving]) / np.abs(delta[moving])
        paced = max(0., min(fraction, float(available.min())))
        if paced < fraction:
            self.paced_updates += 1
        if paced * distance < 1e-8:
            if self.waiting_since is None:
                self.waiting_since = now
            if now - self.waiting_since > TA_SCAN.settle_timeout_s:
                raise RuntimeError("Scan stopped. Follower did not catch up to the held target.")
            return 0.
        self.waiting_since = None
        return paced

    def ready_to_capture(self, measured, error, now):
        if not self.feedback_paced:
            return now - self.at_target >= TA_SCAN.settle_s
        if now - self.at_target > TA_SCAN.settle_timeout_s:
            raise RuntimeError("Scan stopped. Pose failed to settle.")
        if self.still_since is None or np.max(np.abs(measured[:, :5] - self.anchor)) > TA_SCAN.still_deg:
            self.still_since = now
            self.anchor = measured[:, :5].copy()
        return now - self.still_since >= TA_SCAN.settle_s and np.max(error[:, :5]) < TA_SCAN.capture_deg


class Scan(Trajectory):
    """Advance once per fresh policy call. No sleeping or hardware access."""

    def __init__(self, task, side, state, folder):
        if side not in ("right", "left") or (side == "left" and task != "sort"):
            raise ValueError("SO101_SCAN must be right, or left with Sort.")
        if np.any(np.abs(state - HOMES[task]) > TA_SCAN.start_tolerance):
            raise ValueError("Outside scan start tolerance. Verify degree mode and home with the TA.")
        self.side = side
        self.index = 0 if side == "left" else -1
        self.folder = folder
        if np.any(np.abs(state[:, :5]) > [110, 100, 97, 95, 158]):
            raise ValueError("Home readings outside console joint limits.")
        self.model = wrist_model(task, side, np.zeros(11))
        home = state[self.index, :5].copy()
        raised = home.copy()
        raised[2] -= 12
        self.start_path(state, [raised, *VIEWS, raised, home], time.monotonic())
        print(f"Scan armed for {task} {side}. Keep the workspace clear.", flush=True)

    def advance(self, measured, images):
        try:
            return self.step(measured, images, time.monotonic())
        except RuntimeError as exc:
            save_json(self.folder / "scan_stop.json", {
                "reason": str(exc), "stage": self.stage, "side": self.side,
                "elapsed_s": self.last - self.start, "joint_order": JOINTS,
                "measured": measured.tolist(), "previous_target": self.target.tolist(),
                "error": (self.target - measured).tolist(), "paced_updates": self.paced_updates,
                "saved_views": len(list(self.folder.glob("pose-*/state.json"))),
            })
            raise

    def capture_view(self, measured, images, now):
        sample = self.folder / f"pose-{self.stage:02d}"
        sample.mkdir()
        for name, rgb in images.items():
            save_rgb(sample / f"{name}.png", rgb)
        save_json(sample / "state.json", {
            "side": self.side, "elapsed_s": now - self.start,
            "measured": measured.tolist(), "requested": self.target.tolist(),
        })
        print(f"Saved {sample}", flush=True)

    def finished(self):
        save_json(self.folder / "scan_complete.json", {
            "side": self.side, "views": len(VIEWS), "paced_updates": self.paced_updates,
        })
        print(f"Scan complete. Holding start target. Data in {self.folder}", flush=True)


class DummyPolicy:
    """One snapshot per console check. No direct serial, camera or motor access."""

    def __init__(self, config):
        self.dual = config.policy_type == "dual_arm"
        self.reset()

    def reset(self):
        self.captured = False
        self.scan = None
        self.normalized = False
        self.scales = {}

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales):
        self.scales = {side: np.asarray(scale).tolist() for side, scale in scales.items()}

    def get_action(self, observation):
        if self.captured and self.scan is None:
            raise RuntimeError("Calibration is one-shot. Use Check readiness only.")
        self.captured = True
        prompt = observation["prompt"]
        task = "sort" if self.dual else "stack" if "stack" in prompt.lower() else "lift"
        if os.getenv("SO101_ARM_TASK", task) != task:
            raise ValueError("Select the task used for TA positioning.")
        sides = ("left_arm", "right_arm") if self.dual else ("right_arm",)
        views = ("front", "left_wrist", "right_wrist") if self.dual else ("front", "wrist")
        state = {side: np.asarray(observation["state"][side], dtype=np.float32) for side in sides}
        if any(v.shape != (6,) or not np.isfinite(v).all() for v in state.values()):
            raise ValueError("Expected six finite readings per follower.")
        images = observation["images"]
        for name in views:
            if images[name].shape != (480, 640, 3) or images[name].dtype != np.uint8:
                raise ValueError(f"Expected 640 x 480 RGB uint8 from {name}.")

        measured = np.stack(list(state.values()))
        if self.scan is not None:
            return self.scan.advance(measured, images)
        side = os.environ.get("SO101_SCAN", "")
        if side and self.normalized:
            raise ValueError("Motion scan requires --no-normalized. Uncheck Normalized.")
        square = os.environ.get("SO101_SQUARE", "")
        checker = os.environ.get("SO101_CHECKER_MM")
        reference = os.environ.get("SO101_SQUARE_REFERENCE")
        if square and (square not in ("right", "left") or (square == "left" and task != "sort")
                       or side or checker is not None or reference):
            raise ValueError("Use SO101_SQUARE=right (or left for Sort) alone for an uncovered check.")
        if (checker is None) != (reference is None) or reference == "":
            raise ValueError("Set SO101_CHECKER_MM and SO101_SQUARE_REFERENCE together.")
        if checker is not None:
            checker_pitch(checker)
        board_mm = None
        if "SO101_RIGHT_BOARD_MM" in os.environ:
            if checker is not None or square:
                raise ValueError("Unset SO101_RIGHT_BOARD_MM for checkerboard calibration.")
            if side and side != "right":
                raise ValueError("Right-square calibration only supports a right-arm scan.")
            try:
                board_mm = np.array(os.environ["SO101_RIGHT_BOARD_MM"].split(","), dtype=float)
            except ValueError as exc:
                raise ValueError("Set SO101_RIGHT_BOARD_MM to horizontal,vertical in mm.") from exc
            print_scale(board_mm)

        now = datetime.now(UTC)
        root = Path(os.environ.get("SO101_CALIB_DIR", "outputs/calibration")).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        folder = Path(mkdtemp(prefix=f"{task}-{now:%Y%m%d-%H%M%S}-", dir=root))
        print(f"Calibration folder {folder}", flush=True)
        for name in views:
            save_rgb(folder / f"{name}.png", images[name])
        save_json(folder / "capture.json", {
            "uncovered_square": square, "captured_utc": now.isoformat(), "task": task, "prompt": prompt,
            "joint_order": JOINTS, "first_five_units": "normalized" if self.normalized else "degrees",
            "gripper_units": "percent", "state": {s: v.tolist() for s, v in state.items()},
            # The TA console does not supply these scales for normalized Lift.
            "degrees_per_native_unit": self.scales,
        })
        try:
            if square:
                prior = reference_pose("sort_B" if task == "sort" else "single")
                detected = square_edges(images["front"], prior, square)
                pts = project(np.c_[detected, np.zeros(4)], prior)
                preview = images["front"].copy()
                cv2.polylines(preview, [np.rint(pts).astype(np.int32)], True, (0, 235, 255), 2)
                save_rgb(folder / "square.png", preview)
                print(f"Uncovered {square} square saved. Inspect square.png. Use Check readiness only.")
                return measured.ravel().copy()
            board_side = side or "right"
            ref = None
            if reference:
                ref = Path(reference).expanduser()
                meta = json.loads((ref / "capture.json").read_text())
                board_side = meta.get("uncovered_square")
                if board_side not in ("right", "left") or (side and side != board_side):
                    raise ValueError("Select an uncovered reference for the active arm.")
            pose = calibrate(folder, images["front"], task, board_mm, checker=checker,
                             reference=ref, side=board_side)
        except ValueError as exc:
            raise RuntimeError(f"Calibration failed. {exc} Raw snapshot in {folder}") from exc
        if side:
            if saved := os.getenv("SO101_ARM_BOARD"):
                registration, prior = load_pose(Path(saved))
                stationary_checker(images["front"], prior, registration["checker_fit"])
            if board_mm is None and checker is None:
                locate_board(images["front"], pose, side, np.ones(2))
            self.scan = Scan(task, side, measured, folder)
        # Check readiness validates the vector without sending it. The console
        # does not tell policies whether this is Check or the first call of Run.
        return np.concatenate(list(state.values()))


def dictionary():
    if not hasattr(cv2, "aruco") or not hasattr(cv2.aruco, "ArucoDetector"):
        raise ValueError("Target mode requires OpenCV with cv2.aruco.ArucoDetector (4.8+).")
    return cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def print_target(path):
    """Vector A4 artwork. Only regenerating the printout needs reportlab."""
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import mm
    from reportlab.pdfgen import canvas

    pdf = canvas.Canvas(str(path), pagesize=A4)
    pdf.setTitle("SO-101 | Wrist calibration target")
    pdf.scale(mm, mm)
    ink, blue = "#13283D", "#086B75"

    def text(x, y, line, size=10, bold=False, color=ink):
        pdf.setFillColor(color)
        pdf.setFont("Helvetica-Bold" if bold else "Helvetica", size / mm)
        pdf.drawString(x, y, line)

    text(20, 277, "SO-101    /    TRACK 1                                        CAMERA CALIBRATION", 10, True, blue)
    text(20, 264, "Wrist calibration target", 24, True)
    text(20, 255, "Print one copy on flat white paper. Measure before cutting. Use the same sheet for both arms.")
    text(20, 249, "Measure between the end ticks on each ruler in millimetres, even if you printed at actual size.")
    text(20, 237, "HORIZONTAL     __________ mm", 11, True, blue)
    text(110, 237, "VERTICAL     __________ mm", 11, True, blue)
    pdf.setStrokeColor(ink)
    pdf.setLineWidth(.25)
    for vertical in (False, True):
        pdf.saveState()
        if vertical:
            pdf.translate(20, 76)
            pdf.rotate(90)
        else:
            pdf.translate(35, 224)
        pdf.line(0, 0, 140, 0)
        for i in range(141):
            pdf.line(i, 0, i, 4 if i % 10 == 0 else 2.5 if i % 5 == 0 else 1)
            if i % 20 == 0:
                text(i - 1.4, 5, str(i), 8, True)
        pdf.restoreState()
    pdf.setDash(2, 1)
    pdf.setStrokeColor(blue)
    pdf.rect(30, 71, 150, 150)
    pdf.setDash()
    text(96, 217, "ARM EDGE", 7, True)
    pdf.setFillColor("black")
    codes = dictionary()
    for tag in range(36):
        code = cv2.aruco.generateImageMarker(codes, tag, 6)
        for row, col in zip(*np.where(code == 0)):
            pdf.rect(36 + 24*(tag % 6) + 3*col, 212 - 24*(tag // 6) - 3*row, 3, 3, stroke=0, fill=1)
    text(20, 59, "Place the target", 14, True)
    text(20, 51, "1    Cut along the dashed square. Keep the white border. Remove cubes and loose objects.")
    text(20, 44, "2    With the robot stopped, center the sheet inside the taped zone of the arm being scanned.")
    text(20, 37, "3    Put ARM EDGE nearest the robot bases. Keep all tape visible and the sheet flat and still.")
    text(20, 25, "Use the measured horizontal length first, then the vertical length.", 10, True, blue)
    text(20, 18, "python calibrate.py fit-wrist SCAN_FOLDER --horizontal-mm H --vertical-mm V", 9)
    pdf.save()


def markers(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 3
    params.adaptiveThreshWinSizeMax = 53
    corners, ids, _ = cv2.aruco.ArucoDetector(dictionary(), params).detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): pts.reshape(4, 2).astype(float) for i, pts in zip(ids.ravel(), corners) if i < 36}


def tag_xy(tag, scale):
    # OpenCV orders marker corners clockwise from the printed upper left.
    offsets = np.array([[-9, -9], [9, -9], [9, 9], [-9, 9]])
    return (offsets + [24 * (tag % 6) - 60, 24 * (tag // 6) - 60]) * scale


def print_scale(lengths):
    scale = np.asarray(lengths, dtype=float) / 140
    if scale.shape != (2,) or not np.all((scale >= .8) & (scale <= 1.07)):
        raise ValueError("Supply both measured 0 to 140 lengths, horizontal then vertical, 112–149.8 mm each.")
    return scale


RIGHT_CENTER = np.array([np.mean(BARS), np.mean(RAILS[:2])])


def fit_right_board(rgb, prior, board_mm):
    """Estimate the front pose from an aligned sheet alone. No tape required."""
    scale = print_scale(board_mm)
    tags = markers(rgb)
    if len(tags) < 12:
        raise ValueError("Need 12 or more visible front tags. Check focus, lighting and occlusion.")
    ids = sorted(tags)
    # Use marker centers after removing lens distortion. Individual corners
    # can be biased outward by thresholding at this resolution.
    xy = np.stack([tag_xy(i, scale).mean(axis=0)[::-1] for i in ids]) + RIGHT_CENTER
    directions = rays(np.vstack([tags[i] for i in ids])).reshape(-1, 4, 3).mean(axis=1)
    pose, quality = plane_pose(prior, xy, directions)
    quality.update(measured_rulers_mm=np.asarray(board_mm).tolist(),
                   assumed_center_mm=RIGHT_CENTER.tolist(), visible_tags=len(ids))
    return pose, quality


def plane_pose(prior, xy, directions, *, height_mm=FRONT.ta_height_mm):
    xyz = np.c_[xy, np.zeros(len(xy))]
    held = np.arange(len(xy)) % 4 == 1
    if np.min(np.ptp(xy[~held], axis=0)) < FRONT.span_mm:
        raise ValueError("Show markers across the width and height of the target.")
    ok, rv, tv = cv2.solvePnP(xyz[~held], directions[~held, :2], np.eye(3), None,
                              flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("Front marker pose could not be recovered.")
    world_to_cv = cv2.Rodrigues(rv)[0]
    center = -world_to_cv.T @ tv.ravel()
    turn = np.linalg.norm(cv2.Rodrigues(world_to_cv @ rotation(prior).T)[0])
    if not (height_mm[0] < center[2] < height_mm[1] and np.linalg.norm(center[:2] - prior[:2]) < FRONT.prior_mm and turn < FRONT.prior_rad):
        raise ValueError("Implausible pose. Check board placement, print scale and camera orientation.")
    pose = np.r_[center, cv2.Rodrigues(world_to_cv.T @ CV_FROM_SIM)[0].ravel()]
    err = np.linalg.norm(intersect(directions, pose) - xy, axis=1)
    p95 = float(np.percentile(err[held], 95))
    if p95 > FRONT.p95_mm or np.max(err) > FRONT.max_mm:
        raise ValueError("Inconsistent marker positions. Check sheet flatness and ruler measurements.")
    return pose, {"held_out_points": int(held.sum()), "p95_mm": p95,
                  "median_mm": float(np.median(err[held]))}


# The visible inner edges in the TA recordings vary by several mm, especially
# near the outer rail. This gates registration separately from the wrist fit.
SQUARE_TOLERANCE_MM = FRONT.square_mm


def square_corners(side):
    # Inside edges of the 18 mm tape. Clear opening is 164 by 166 mm.
    return checker_center(side) + np.array([[-82, -83], [-82, 83], [82, 83], [82, -83]])


def square_edges(rgb, pose, side, *, project_fn=project):
    """Fit the four inside tape edges even when fingers interrupt a strip."""
    gray = checker_image(rgb, pose, side, project_fn=project_fn)
    _, dark = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    lines = []
    for axis, sign in [(0, -1), (1, 1), (0, 1), (1, -1)]:
        # Each row runs from outside toward the clear opening.
        rows = dark.T if axis == 0 else dark
        rows = rows[:, ::-sign]
        mid = len(rows) // 2
        rows = rows[mid-140:mid+140:2]
        target = rows.shape[1] // 2 - (164 if axis == 0 else 166)
        row, edge = np.where((rows[:, :-1] == 1) & (rows[:, 1:] == 0))
        good = (np.abs(edge - target) < 96) & (edge >= 8)
        row, edge = row[good], edge[good]
        good = (rows[row, edge-8] == 1) & (rows[row, edge+9] == 0)
        x, y = 2*row[good] - 140, edge[good] + .5
        # Vote for a nearly axis-aligned line before subpixel refinement.
        # Favor the expected edge over a second parallel divider strip.
        best, support = 0, None
        for slope in np.linspace(-.32, .32, 33):
            intercept = y - slope*x
            hist = np.bincount(np.rint(intercept).astype(int), minlength=rows.shape[1])
            votes = np.convolve(hist, np.ones(9), mode="same")
            score = votes / (1 + np.abs(np.arange(len(votes)) - target) / 100)
            if score.max() > best:
                best = score.max()
                support = np.abs(intercept - score.argmax()) < 5
        if support is None or support.sum() < 44 or np.ptp(x[support]) < 110:
            raise ValueError("Show all four inside edges of the empty square. Check framing and exposure.")
        pts = np.stack((x[support], y[support] - rows.shape[1]/2), axis=1).astype(np.float32)
        dx, dy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, .01, .01).ravel()
        line = np.array([sign*dx, dy, (dx*y0 - dy*x0) / 2])
        lines.append(line if axis == 0 else line[[1, 0, 2]])
    corners = np.cross(np.roll(lines, 1, axis=0), lines)
    points = corners[:, :2] / corners[:, 2:] + checker_center(side)
    lengths = np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1)
    if not np.all((lengths > FRONT.opening_mm[0]) & (lengths < FRONT.opening_mm[1])):
        raise ValueError("Unexpected tape dimensions. Check square, camera orientation and visible edges.")
    return points


def register_square(folder, reference, task, side, provisional, quality):
    """Recover world axes from the uncovered tape using the checkerboard pose."""
    capture = json.loads((reference / "capture.json").read_text())
    if capture["task"] != task or capture.get("uncovered_square") != side:
        raise ValueError("Use an uncovered square check for the same task and side.")
    before = read_rgb(reference / "front.png")
    observed = square_edges(before, provisional, side)
    pose = align_square(observed, provisional, side, quality, reference)
    save_rgb(folder / "uncovered.png", before)
    save_rgb(folder / "square_overlay.png", overlay(before, pose, {}, board=side))
    return pose


def square_alignment(observed, side):
    """Align a checker-derived pose to the four observed inside tape corners."""
    nominal = square_corners(side)
    # Orthogonal Procrustes, fixed metric scale from the printed ruler.
    # observed @ R.T + translation maps sheet coordinates to station coordinates.
    u, _, vt = np.linalg.svd((nominal - nominal.mean(0)).T @ (observed - observed.mean(0)))
    rot = u @ vt
    shift = nominal.mean(0) - rot @ observed.mean(0)
    errors = np.linalg.norm(observed @ rot.T + shift - nominal, axis=1)
    center = rot @ checker_center(side) + shift
    valid = (np.linalg.det(rot) > 0 and rot[0, 0] >= FRONT.yaw_cos and errors.max() <= SQUARE_TOLERANCE_MM
             and np.max(np.abs(center - checker_center(side))) <= FRONT.center_mm)
    return rot, shift, errors, center, bool(valid)


def align_square(observed, provisional, side, quality, reference):
    """Apply the same registration checks used by the live placement guide."""
    rot, shift, errors, center, valid = square_alignment(observed, side)
    if not valid:
        raise ValueError("Square and paper disagree. Check scale, centering and camera stability. Retake both checks.")
    change = np.eye(3)
    change[:2, :2] = rot
    camera = change @ provisional[:3] + np.r_[shift, 0.]
    axes = change @ cv2.Rodrigues(provisional[3:])[0]
    pose = np.r_[camera, cv2.Rodrigues(axes)[0].ravel()]
    quality.update(board_center_mm=center.tolist(), board_rotation=rot.tolist(),
                   board_offset_mm=(center - checker_center(side)).tolist(),
                   board_yaw_deg=float(np.degrees(np.arctan2(rot[1, 0], rot[0, 0]))),
                   square_max_error_mm=float(errors.max()), reference=str(reference.resolve()))
    print(f"Sheet offset {np.round(center-checker_center(side), 1)} mm, "
          f"yaw {quality['board_yaw_deg']:.2f} degrees. Maximum square error {errors.max():.1f} mm. "
          "Inspect square_overlay.png.")
    return pose


def checker_world(quality):
    side = quality["side"]
    local = checker_xy(quality["square_mm"], side) - checker_center(side)
    return local @ np.array(quality["board_rotation"]).T + quality["board_center_mm"]


def stationary_checker(rgb, pose, quality):
    """Check the sheet against its initial pose despite partial arm occlusion."""
    xy = checker_world(quality)
    image = checker_image(rgb, pose, quality["side"])
    uv = ((xy - checker_center(quality["side"])) * 2 + [330, 300])[:, ::-1]
    refined = cv2.cornerSubPix(image, uv.astype(np.float32), (9, 9), (-1, -1),
                              (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .01))
    offsets = np.array([[-9, -9], [9, 9], [-9, 9], [9, -9]])
    samples = (refined[:, None] + offsets).astype(np.float32)
    values = cv2.remap(image, samples, None, cv2.INTER_LINEAR).astype(float)
    polarity = 2 * (np.indices((9, 6)).sum(axis=0).ravel() % 2) - 1
    contrast = (values[:, :2].mean(1) - values[:, 2:].mean(1)) * polarity
    visible = contrast > TA_SCAN.front_contrast
    if visible.sum() < TA_SCAN.front_corners or np.median(np.linalg.norm(uv[visible] - refined[visible], axis=1)) > TA_SCAN.front_shift_px:
        raise ValueError("Checkerboard moved or obscured. Keep the sheet and camera fixed and repeat.")
    return int(visible.sum())


def checker_pitch(measurement):
    """The landscape PDF uses a single 100 mm scale bar and square pixels."""
    try:
        mm = float(measurement)
    except (TypeError, ValueError) as exc:
        raise ValueError("Set SO101_CHECKER_MM to the measured length of the 100 mm bar.") from exc
    if not FRONT.bar_mm[0] <= mm <= FRONT.bar_mm[1]:
        raise ValueError("Measure the 100 mm bar in mm. Reprint closer to actual size.")
    return 22. * mm / 100.


def checker_center(side):
    return np.array([np.mean(BARS), np.mean(RAILS[:2] if side == "right" else RAILS[-2:])])


def checker_xy(pitch, side):
    # The PDF's long axis runs away from the bases. The short edge with
    # black squares at both ends is nearest the bases. Inner corners only.
    return checker_center(side) + np.indices((9, 6)).reshape(2, -1).T * pitch - np.array([4, 2.5]) * pitch


def checker_image(rgb, pose, side, *, project_fn=project):
    """Remove front lens distortion and most perspective before grid detection."""
    rc = np.indices((660, 600), dtype=float).reshape(2, -1).T
    xy = (rc - [330, 300]) / 2 + checker_center(side)
    uv = project_fn(np.c_[xy, np.zeros(len(xy))], pose)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.remap(gray, uv.reshape(660, 600, 2).astype(np.float32), None,
                     cv2.INTER_LINEAR, borderValue=255)


def check_far_edge(gray, cells):
    """Anchor an incomplete grid to the far white margin and check polarity."""
    # Sample all seven squares of the last row and the margin beyond it.
    # An occlusion at the near end is common. Never silently index a grid
    # truncated at the far end, or accept a sheet turned through 180 degrees.
    ij = np.indices(cells.shape[:2]).reshape(2, -1).T
    transform, _ = cv2.findHomography(ij.astype(float), cells.reshape(-1, 2))
    samples = np.array([[len(cells) - 1 + d, j - .5] for d in (.5, 1.4) for j in range(7)])
    uv = cv2.perspectiveTransform(samples[None], transform)[0]
    row, margin = cv2.remap(gray, uv.reshape(2, 7, 2).astype(np.float32),
                            None, cv2.INTER_LINEAR).astype(float)
    white, black = np.median(row[::2]), np.median(row[1::2])
    if white - black < 40 or np.count_nonzero(margin > (white + black)/2) < 6:
        raise ValueError("Show the far white margin. The two black end squares must face the bases.")


class GridNotVisible(ValueError):
    """Too little checkerboard is visible for independent registration."""


def fit_checker(rgb, prior, side, measurement, *, project_fn=project, rays_fn=rays, height_mm=FRONT.ta_height_mm):
    pitch = checker_pitch(measurement)
    gray = checker_image(rgb, prior, side, project_fn=project_fn)
    # LARGER can return just the middle 6x6 of a fully visible board.
    # Try all 54 corners first so that an interior row isn't read as the margin.
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE
    ok, corners, meta = cv2.findChessboardCornersSBWithMeta(gray, (6, 9), flags)
    if not ok:
        flags = cv2.CALIB_CB_LARGER | cv2.CALIB_CB_NORMALIZE_IMAGE
        ok, corners, meta = cv2.findChessboardCornersSBWithMeta(gray, (6, 6), flags)
    if not ok:
        raise GridNotVisible("Show the full checkerboard width and at least six inner rows.")
    cells = corners.reshape(*meta.shape, 2)
    if abs(cells[0, -1, 1] - cells[0, 0, 1]) > abs(cells[-1, 0, 1] - cells[0, 0, 1]):
        cells = cells.transpose(1, 0, 2)
    if cells[-1, 0, 1] < cells[0, 0, 1]:
        cells = cells[::-1]
    if cells[0, -1, 0] < cells[0, 0, 0]:
        cells = cells[:, ::-1]
    if cells.shape[1] != 6 or not 6 <= len(cells) <= 9:
        raise GridNotVisible("Expected the 9 by 6 target with its long axis pointing away from the bases.")
    check_far_edge(gray, cells)
    xy = checker_xy(pitch, side)[-(len(cells) * 6):]
    approx = (cells.reshape(-1, 2)[:, ::-1] - [330, 300]) / 2 + checker_center(side)
    pixels = project_fn(np.c_[approx, np.zeros(len(approx))], prior)
    if np.any(pixels < WRIST_LIMITS.border_px) or np.any(pixels > np.array(rgb.shape[1::-1])-1-WRIST_LIMITS.border_px):
        raise ValueError("Checkerboard at image edge. Check framing.")
    # Refine at native resolution after identifying the grid in the rectified view.
    uv = cv2.cornerSubPix(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), pixels.astype(np.float32),
                          (3, 3), (-1, -1), (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .01))
    pose, quality = plane_pose(prior, xy, rays_fn(uv), height_mm=height_mm)
    quality.update(side=side, ruler_mm=float(measurement), square_mm=pitch,
                   visible_corners=len(xy))
    return pose, quality


def wrist_checker(rgb, q, task, side, quality):
    """Match a partial, unnumbered checker using the measured pose as a prior."""
    model = wrist_model(task, side, np.zeros(11))
    xy = checker_world(quality)
    xyz = np.c_[xy, np.zeros(len(xy))]
    uv = wrist_residual(model, side, (q, xyz, np.zeros_like(xy)))
    return match_wrist_grid(rgb, q, xyz, uv)


def match_wrist_grid(rgb, q, xyz, uv):
    """Match the visible checker corners given a predicted 640 x 480 grid."""
    # Rectify the visible subset in square units, with 40 pixels per cell.
    grid = np.indices((9, 6)).reshape(2, -1).T
    ref = (grid[:, ::-1] + 1) * 40.
    corners = [0, 5, 48, 53]
    matrix = cv2.getPerspectiveTransform(uv[corners].astype(np.float32), ref[corners].astype(np.float32))
    raw = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.warpPerspective(raw, matrix, (280, 400), borderValue=128)
    peaks = cv2.goodFeaturesToTrack(gray, 100, .025, 16, blockSize=5)
    if peaks is None:
        return None
    pts = cv2.cornerSubPix(gray, peaks, (6, 6), (-1, -1),
                           (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, .01)).reshape(-1, 2)
    # The two diagonally opposed quadrants must share their colour.
    offsets = np.array([[-10, -10], [10, 10], [-10, 10], [10, -10]])
    samples = (pts[:, None, :] + offsets).astype(np.float32)
    inv = np.linalg.inv(matrix)
    source = cv2.perspectiveTransform(samples, inv)
    inside = ((source >= 3) & (source < [637, 477])).all(axis=(1, 2))
    values = cv2.remap(gray, samples, None, cv2.INTER_LINEAR).astype(float)
    diff = values[:, :2].mean(axis=1) - values[:, 2:].mean(axis=1)
    spread = np.maximum(np.abs(values[:, 0] - values[:, 1]), np.abs(values[:, 2] - values[:, 3]))
    keep = inside & (np.abs(diff) > WRIST_LIMITS.match_contrast) & (spread < np.abs(diff) * WRIST_LIMITS.spread_ratio)
    if keep.sum() < 5:
        return None
    # Same-polarity lattice aliases are one diagonal apart. Leave a guard
    # band at their midpoint rather than guessing an absolute corner ID.
    delta = pts[keep, None, :] - ref
    distance = np.abs(delta).sum(axis=2)
    white = grid.sum(axis=1) % 2 == 1
    distance[(diff[keep, None] > 0) != white] = np.inf
    ids = distance.argmin(axis=1)
    residual = delta[np.arange(len(ids)), ids]
    good = distance.min(axis=1) < WRIST_LIMITS.match_cells * 40
    if good.sum() < 5:
        return None
    shift = np.median(residual[good], axis=0)
    good &= np.linalg.norm(residual - shift, axis=1) < WRIST_LIMITS.match_shift_px
    ids = ids[good]
    if len(ids) < 5 or len(np.unique(ids)) != len(ids) or np.min(np.ptp(grid[ids], axis=0)) < 1:
        return None
    pixels = cv2.perspectiveTransform(pts[keep][good, None], inv).reshape(-1, 2)
    return q, xyz[ids], pixels


def locate_board(rgb, pose, side, scale):
    """Register the measured print to the table using front marker centers."""
    tags = markers(rgb)
    if len(tags) < 6:
        raise ValueError("Need at least six front markers. Check lighting, focus and target placement.")
    local = np.stack([tag_xy(i, scale).mean(axis=0) for i in tags])
    pixels = np.vstack(list(tags.values()))
    xy = intersect(rays(pixels), pose).reshape(-1, 4, 2).mean(axis=1)
    # Convert sheet (across, down) to table (away, left), then fit only yaw
    # and translation. Preserve both measured dimensions, including shrinkage.
    source = local[:, ::-1].copy()
    transform, inliers = cv2.estimateAffinePartial2D(source, xy, ransacReprojThreshold=3)
    if transform is None or inliers.sum() < 6:
        raise ValueError("Inconsistent front markers.")
    keep = inliers.ravel().astype(bool)
    if np.min(np.ptp(source[keep], axis=0)) < 45:
        raise ValueError("Too little of the printed board is visible.")
    rot = transform[:, :2] / np.linalg.norm(transform[:, 0])
    center = np.median(xy[keep] - source[keep] @ rot.T, axis=0)
    expected = RIGHT_CENTER if side == "right" else [250, 479]
    if rot[0, 0] < .98 or np.max(np.abs(center - expected)) > 15:
        raise ValueError(f"Center the target in the {side} zone, ARM EDGE nearest the bases.")
    return center, rot, np.linalg.norm(transform[:, 0]), int(keep.sum())


# SO101/so101.urdf joint origins in mm and roll, pitch, yaw in radians.
ORIGINS = [
    ([38.8353, 0, 62.4], [3.14159, 0, -3.14159]),
    ([-30.3992, -18.2778, -54.2], [-1.5708, -1.5708, 0]),
    ([-112.57, -28, 0], [0, 0, 1.5708]),
    ([-134.9, 5.2, 0], [0, 0, -1.5708]),
    ([0, -61.1, 18.1], [1.5708, .0486795, 3.14159]),
]


def basis(rpy):
    matrix = np.eye(3)
    for angle, axis in zip(rpy, np.eye(3)):
        matrix = cv2.Rodrigues(axis * angle)[0] @ matrix
    return matrix


BASES = [(xyz, basis(rpy)) for xyz, rpy in ORIGINS]
# ta_refined task settings. Root delta, joint delta, lens shift, optical
# correction and focal length. Keep the last joint fixed: a roll zero and
# a rotation of the whole camera mount cannot be separated by this target.
RIGHT_ZERO = [-1.508685, 1.932498, -10.907224, -2.368114, .582689]
# wiki/calibration_info.md at bcd319c. These are policy hypotheses. In
# particular, the Sort session fit below differs from the complete B vector.
JOINT_HYPOTHESES = {
    "right": {"A": [0.] * 5, "B": RIGHT_ZERO, "C": [-2.13, .25, -7.89, -5., 3.89]},
    "left": {"A": [0.] * 5, "B": [-2.930968, -.796188, -5.558422, .226746, -.122742],
             "C": [-3.06, -.73, -5.34, -2.21, 4.47]},
}
WRIST = {
    ("lift", "right"): ([-12.02863, -1.24774, -.43354], RIGHT_ZERO,
                        [2, 28, 60], [-.09765, -2.16730, -.54768], 1205.9423),
    ("stack", "right"): ([-15.02863, -2.24774, 1.56646], RIGHT_ZERO,
                         [2.1969, 29.6362, 58.1791], [.70062, -2.09887, -.61554], 1194.585),
    ("sort", "right"): ([-12.18863, -3.14774, -.71354],
                        [-1.808685, 1.692498, -10.797224, -3.008114, .672689],
                        [2.3091, 29.0978, 61.0935], [1.17864, -2.21869, -.63609], 1183.33),
    ("sort", "left"): ([2.38090, -7.95335, -.50832],
                       [-2.130968, -.796188, -5.558422, -.773255, 4.877258],
                       [1.9264, 28.0142, 61.5747], [3.34633, -3.44176, .80136], 1123.94),
}


def wrist_model(task, side, adjustment):
    root, zero, shift, aim, focal = WRIST[task, side]
    return {"root_delta_world_mm": root,
            "joint_delta_deg": (np.array(zero) + np.r_[adjustment[:4], 0]).tolist(),
            "wrist_delta_gripper_mm": (shift + adjustment[4:7]).tolist(),
            "wrist_delta_optical_rotvec_deg": (aim + adjustment[7:10]).tolist(),
            "wrist_focal_px": float(focal + adjustment[10])}


def gripper_pose(q, side, model):
    right = side == "right"
    p = np.array([22.36485, 119 if right else 481, 2.40026]) + model["root_delta_world_mm"]
    r = np.eye(3)
    for (xyz, frame), angle in zip(BASES, np.deg2rad(q[:5] + model["joint_delta_deg"])):
        p += r @ xyz
        r = r @ frame @ cv2.Rodrigues(np.array([0., 0., angle]))[0]
    return p, r


def wrist_pose(q, side, model):
    """Camera center and OpenCV axes in the station frame, using measured degrees."""
    p, r = gripper_pose(q, side, model)
    right = side == "right"
    mount = [-1.51092, 2.14978, -3.26234] if right else [-5.54635, 2.40395, -2.24080]
    board = np.diag([-1., -1., 1.]) @ basis([-3.14159, 1.1344639, 1.5707968])
    optics = cv2.Rodrigues(np.deg2rad(mount))[0] @ cv2.Rodrigues(
        np.deg2rad(model["wrist_delta_optical_rotvec_deg"]))[0]
    p += r @ (np.array([0, 38.3, -68]) + model["wrist_delta_gripper_mm"])
    return p, r @ board @ CV_FROM_SIM.T @ optics


def wrist_residual(model, side, sample, *, table=False):
    q, xyz, uv = sample
    p, axes = wrist_pose(q, side, model)
    f = model["wrist_focal_px"]
    if table:
        world = np.c_[(uv - [320, 240]) / f, np.ones(len(uv))] @ axes.T
        return p[:2] - p[2] * world[:, :2] / world[:, 2:] - xyz[:, :2]
    camera = (xyz - p) @ axes
    if np.min(camera[:, 2]) <= 20:
        raise ValueError("Markers behind wrist camera. Check arm and input units.")
    return camera[:, :2] / camera[:, 2:] * f + [320, 240] - uv


# Four standard deviations, shared by the solver and exported policy validation.
JOINT_SIGMA_DEG = 1.5
MAX_SIGMA = 4


def solve_wrist(task, side, train, fixed_joints=None):
    """Regularized multi-view reprojection fit, with robust corner weights."""
    # A single plane and a small sweep do not fully separate base, joint and
    # lens errors. Anchor the base and penalize deviations from the demo fit.
    sigma = np.array([JOINT_SIGMA_DEG]*4 + [3.]*3 + [3.]*3 + [40.])

    def settings(delta):
        model = wrist_model(task, side, delta)
        if fixed_joints is not None:
            model["joint_delta_deg"] = fixed_joints
        return model

    def errors(delta):
        model = settings(delta)
        return np.vstack([wrist_residual(model, side, s) for s in train]).ravel()

    delta = np.zeros(11)
    for _ in range(15):
        err = errors(delta)
        steps = sigma * 1e-4
        jac = np.column_stack([errors(delta + d) - err for d in np.diag(steps)]) / steps
        weights = 1 / np.sqrt(1 + (err / 5)**2)
        penalty = np.diag(5. / sigma)
        update = np.linalg.lstsq(np.vstack((jac * weights[:, None], penalty)),
                                 -np.r_[err * weights, penalty @ delta], rcond=None)[0]
        delta += update
        if np.max(np.abs(delta / sigma)) > MAX_SIGMA:
            raise ValueError("Implausible wrist correction. Verify target scale, camera and joint units.")
        if np.max(np.abs(update / sigma)) < 1e-5:
            break
    return settings(delta)


def read_rgb(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def scan_observations(folder, horizontal, vertical):
    data, pose = load_pose(folder)
    task = data["task"]
    checker = data.get("checker_fit")
    if checker:
        if horizontal is not None or vertical is not None:
            raise ValueError("The checker scale was recorded during capture. Omit the ArUco ruler flags.")
    else:
        scale = print_scale([horizontal, vertical])
    if "board_fit" in data and not np.allclose(
        data["board_fit"]["measured_rulers_mm"], [horizontal, vertical]
    ):
        raise ValueError("Use the same measured ruler lengths as SO101_RIGHT_BOARD_MM during capture.")
    samples = {}
    registrations = []
    side = None
    for number in range(1, len(VIEWS) + 1):
        directory = folder / f"pose-{number:02d}"
        info = json.loads((directory / "state.json").read_text())
        if side is not None and side != info["side"]:
            raise ValueError("Scan contains different arms.")
        side = info["side"]
        q = np.array(info["measured"])[0 if side == "left" else -1]
        if np.max(np.abs(q[:5] - VIEWS[number-1])) > TA_SCAN.capture_deg:
            raise ValueError(f"Unexpected joint readings in {directory}")
        name = f"{side}_wrist" if task == "sort" else "wrist"
        if checker:
            if side != checker["side"]:
                raise ValueError("Checkerboard and scan arm differ.")
            visible = stationary_checker(read_rgb(directory / "front.png"), pose, checker)
            sample = wrist_checker(read_rgb(directory / f"{name}.png"), q, task, side, checker)
            if sample is None:
                print(f"Skipping {directory.name}, ambiguous or insufficient checker corners.")
                continue
            samples[number] = sample
            print(f"{directory.name}   {visible} front corners   {len(sample[1])} wrist corners")
            continue
        tags = markers(read_rgb(directory / f"{name}.png"))
        if len(tags) < 2:
            print(f"Skipping {directory.name}, fewer than two wrist markers.")
            continue
        center, rot, ratio, count = locate_board(read_rgb(directory / "front.png"), pose, side, scale)
        if abs(ratio - 1) > TA_SCAN.scale_error:
            raise ValueError("Print scale disagrees with the front camera. Verify both ruler measurements.")
        registrations.append((center, rot))
        local = np.vstack([tag_xy(i, scale) for i in tags])
        samples[number] = (q, local[:, ::-1], np.vstack(list(tags.values())))
        print(f"{directory.name}   {count} front tags   {len(tags)} wrist tags")
    if len(samples) < TA_SCAN.min_views:
        raise ValueError(f"Need at least {TA_SCAN.min_views} usable views. Check exposure, focus and target position.")
    if checker:
        return task, side, np.array(checker["board_center_mm"]), samples
    centers, rotations = map(np.array, zip(*registrations))
    center = np.median(centers, axis=0)
    angle = np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])
    yaw = np.median(angle)
    if np.max(np.linalg.norm(centers - center, axis=1)) > TA_SCAN.registration_mm or np.max(np.abs(angle - yaw)) > TA_SCAN.registration_rad:
        raise ValueError("Board registration changed during the scan. Secure the target and check camera stability.")
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    for number, (q, local, uv) in samples.items():
        samples[number] = (q, np.c_[local @ rot.T + center, np.zeros(len(local))], uv)

    return task, side, center, samples


def fit_wrist(folder, horizontal=None, vertical=None, verify=None):
    task, side, center, samples = scan_observations(folder, horizontal, vertical)
    # Split by entire poses, never by adjacent corners of the same marker.
    keys = list(samples)
    held = [keys[2], keys[-3]]
    prior = wrist_model(task, side, np.zeros(11))
    train = [s for k, s in samples.items() if k not in held]
    model = solve_wrist(task, side, train)

    def score(settings, numbers, observations=samples):
        def distances(table):
            err = np.vstack([wrist_residual(settings, side, observations[k], table=table) for k in numbers])
            return np.linalg.norm(err, axis=1)
        px, mm = distances(False), distances(True)
        return {"median_px": float(np.median(px)), "p95_px": float(np.percentile(px, 95)),
                "median_mm": float(np.median(mm)), "p95_mm": float(np.percentile(mm, 95))}

    before, after = score(prior, held), score(model, held)
    print(f"Held-out poses {held}. Table error p95 {before['p95_mm']:.2f} -> {after['p95_mm']:.2f} mm. "
          f"Pixel error p95 {before['p95_px']:.1f} -> {after['p95_px']:.1f}.")
    passed = after["p95_mm"] < min(3., before["p95_mm"]) and after["median_mm"] < before["median_mm"]
    data, _ = load_pose(folder)
    lengths = [data["checker_fit"]["ruler_mm"]] if "checker_fit" in data else [horizontal, vertical]
    result = {"task": task, "side": side, "measured_rulers_mm": lengths,
              "board_center_mm": center.tolist(), "held_out_poses": held,
              "prior_validation": before, "fit_validation": after,
              "per_pose": {k: score(model, [k]) for k in samples},
              "improved_and_under_3mm": passed,
              "candidate_setup": {"arm": {"ta": {side: model}}}}
    repeat = None
    if verify is not None:
        if folder.resolve() == verify.resolve():
            raise ValueError("Use a separate repeat scan for verification.")
        task2, side2, _, repeat = scan_observations(verify, horizontal, vertical)
        if (task2, side2) != (task, side):
            raise ValueError("Use the same task and arm for verification.")
        original, fitted = score(prior, repeat, repeat), score(model, repeat, repeat)
        passed = (passed and fitted["p95_mm"] < min(3., original["p95_mm"])
                  and fitted["median_mm"] < original["median_mm"])
        result.update(verification_folder=str(verify.resolve()), prior_repeat=original,
                      fit_repeat=fitted, improved_and_under_3mm=passed)
        print(f"Repeat scan p95 {original['p95_mm']:.2f} -> {fitted['p95_mm']:.2f} mm.")
    # Isolate joint-vector sensitivity. All three use the same task base,
    # first with the same lens, then with optics alone fitted on training views.
    # This cannot reproduce the guide's closed-loop policy or grasp tests.
    hypotheses = {}
    for label, angles in JOINT_HYPOTHESES[side].items():
        row = {"joint_delta_deg": angles, "jaw_offset_pct": 0.0}
        hypotheses[label] = row
        try:
            fixed = score({**prior, "joint_delta_deg": angles}, held)
            row["same_optics"] = fixed
            optical_fit = solve_wrist(task, side, train, fixed_joints=angles)
            row["refitted_optics"] = score(optical_fit, held)
            if repeat is not None:
                row["repeat_refitted_optics"] = score(optical_fit, repeat, repeat)
        except (ValueError, np.linalg.LinAlgError) as exc:
            row["unavailable"] = str(exc)
        scores = [f"{row[key]['p95_mm']:.2f}" if key in row else "n/a"
                  for key in ("same_optics", "refitted_optics")]
        print(f"{label} held-out p95 mm   shared optics {scores[0]}   refitted optics {scores[1]}")
    result["joint_hypotheses"] = hypotheses
    save_json(folder / "wrist_fit.json", result)
    if not passed:
        raise ValueError("Wrist fit did not pass validation. Keep the prior. See wrist_fit.json.")
    print(f"Passed. Candidate simulator settings in {folder / 'wrist_fit.json'}.")
    if verify is None:
        print("For an independent check, repeat the scan and add --verify REPEAT_FOLDER.")


def load_pose(folder):
    path = folder / "calibration.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    rot = np.array(data["world_to_cv_rotation"]).T @ CV_FROM_SIM
    pose = np.r_[data["camera_center_mm"], cv2.Rodrigues(rot)[0].ravel()]
    return data, pose


def compare(folders):
    first = None
    for folder in folders:
        data, pose = load_pose(folder)
        grid = project(GRID, pose)
        if first is None:
            first = grid
        drift = np.linalg.norm(grid - first, axis=1).max()
        source = data.get("front_source", "tape")
        quality = data[f"{source}_fit"]
        print(f"{folder.name}   {source} p95 {quality['p95_mm']:.2f} mm   "
              f"max shift vs first {drift:.2f} px   "
              f"vs {data['reference']} {data['max_grid_shift_from_reference_px']:.2f} px")


def front_grid(pose, reference):
    """The physical camera stays fixed when changing the task's destination view."""
    pixels = np.indices((480, 640)).reshape(2, -1)[::-1].T
    xy = intersect(rays(pixels), reference_pose(reference), z_mm=15)
    source = project(np.c_[xy, np.full(len(xy), 15.)], pose)
    return source.reshape(480, 640, 2).astype(np.float32)


def export_map(folder):
    """Offline, destination-to-source cv2.remap at the cube mid-height."""
    data, pose = load_pose(folder)
    grid = front_grid(pose, data["reference"])
    front = cv2.imread(str(folder / ("uncovered.png" if "checker_fit" in data else "front.png")))
    if front is None:
        raise ValueError("Missing front.png")
    aligned = cv2.remap(front, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    save_rgb(folder / "aligned.png", cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))
    np.save(folder / "front_map.npy", grid)
    print(f"Saved aligned.png and front_map.npy in {folder}. "
          "Approximation at z = 15 mm only. Inspect for parallax and border stretching.")
    return grid


def wrist_transform(q, task, side, fitted, *, station=False):
    """Map reference pixels to captured pixels on the cube mid-height plane."""
    reference = wrist_model(task, side, np.zeros(11))
    if station:
        # Render the simulated wrist at the physical joint angles used by the
        # policy. Keep the optical source in its original roll/mount convention.
        roll = 0. if "mount" in fitted else JOINT_HYPOTHESES[side]["B"][4]
        joints = [*fitted["joint_delta_deg"][:4], roll]
        reference = {**reference, "joint_delta_deg": joints}
    origin, axes = wrist_pose(q, side, reference)
    if station and "mount" in fitted:
        p, r = gripper_pose(q, side, fitted)
        mount = np.asarray(fitted["mount"])
        source, source_axes = p + r @ mount[:3, 3], r @ mount[:3, :3]
    else:
        source, source_axes = wrist_pose(q, side, fitted)

    def intrinsic(model):
        if "K" in model:
            return np.asarray(model["K"])
        f = model["wrist_focal_px"]
        return np.array([[f, 0, 320.], [0, f, 240.], [0, 0, 1.]])

    # Intersect a world ray d with z=15. Its direction from the source
    # center is proportional to d + (origin-source) * d.z / (15-origin.z).
    if origin[2] <= 15 or source[2] <= 15:
        raise ValueError("Wrist camera below the alignment plane")
    plane = np.eye(3)
    plane[:, 2] += (origin - source) / (15. - origin[2])
    return intrinsic(fitted) @ source_axes.T @ plane @ axes @ np.linalg.inv(intrinsic(reference))


def check_wrist(task, side, model):
    if (task, side) not in WRIST:
        raise ValueError("Wrist calibration does not match the selected task and arm")
    prior = wrist_model(task, side, np.zeros(11))
    for key, base in prior.items():
        value = np.asarray(model.get(key))
        if value.dtype.kind not in "iuf" or value.shape != np.shape(base) or not np.isfinite(value).all():
            raise ValueError(f"Invalid wrist parameter {key}")
    delta = np.subtract(model["joint_delta_deg"], prior["joint_delta_deg"])
    if not np.allclose(model["root_delta_world_mm"],prior["root_delta_world_mm"],atol=1e-6):
        raise ValueError("Changed fixed base geometry")
    if np.max(np.abs(delta[:4])) > MAX_SIGMA * JOINT_SIGMA_DEG or abs(delta[4]) > 1e-6:
        raise ValueError("Joint fit exceeds solver bounds or changes fixed wrist roll")
    if model["wrist_focal_px"] <= 0:
        raise ValueError("Invalid wrist focal length")


def check_arm_set(task, wrists):
    required = {"left", "right"} if task == "sort" else {"right"}
    if not isinstance(wrists, dict) or (wrists and set(wrists) != required):
        raise ValueError(f"{task} requires wrist fits for {sorted(required)} or a front-only profile")


def align_wrist(image, q, task, side, model, *, station=False):
    if station and "mount" in model:
        image = cv2.undistort(image, np.array(model["K"]), np.array(model["D"]))
    transform = wrist_transform(q, task, side, model, station=station)
    return cv2.warpPerspective(
        image, transform, (640, 480), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE)


def validate_front(data):
    source = data.get("front_source", "tape")
    limit = {"tape": 4, "checker": FRONT.p95_mm, "board": FRONT.p95_mm}.get(source)
    if data["task"] not in HOMES or limit is None or not 0 <= data[f"{source}_fit"]["p95_mm"] <= limit:
        raise ValueError("Invalid task or front fit")
    if source == "checker" and not 0 <= data["checker_fit"]["square_max_error_mm"] <= SQUARE_TOLERANCE_MM:
        raise ValueError("Invalid square registration")


def export_policy(front, wrists, output, *, station=False):
    """Export a task profile or one physical station shared across tasks."""
    data, camera = load_pose(front)
    validate_front(data)
    task = data["task"]
    if station and (task != "sort" or len(wrists) != 2):
        raise ValueError("A TA station needs both Sort scans")
    if station:
        # Compare camera registration over both sides of the table.
        for folder in wrists:
            other, pose = load_pose(folder)
            validate_front(other)
            shift = np.linalg.norm(project(GRID, camera) - project(GRID, pose), axis=1)
            if other["task"] != task or not np.isfinite(shift).all() or shift.max() > FRONT.shift_px:
                raise ValueError(f"Front registrations differ by up to {shift.max():.2f} px. Check both boards.")
    models = {}
    for folder in wrists:
        result = json.loads((folder / "wrist_fit.json").read_text())
        side = result["side"]
        if result["task"] != task or side in models:
            raise ValueError("Use one fit per arm for the same task as the front capture")
        if result["improved_and_under_3mm"] is not True:
            raise ValueError("Wrist validation failed")
        for split in ("validation", "repeat"):
            if split == "repeat" and "verification_folder" not in result:
                continue
            fit, prior = result["fit_" + split], result["prior_" + split]
            if not (0 <= fit["p95_mm"] < min(3., prior["p95_mm"])
                    and 0 <= fit["median_mm"] < prior["median_mm"]):
                raise ValueError(f"Wrist {split} did not improve")
        model = result["candidate_setup"]["arm"]["ta"][side]
        check_wrist(task, side, model)
        models[side] = model
        # Preview the same warp used at inference on a reserved pose.
        pose = folder / f"pose-{result['held_out_poses'][0]:02d}"
        q = np.array(json.loads((pose / "state.json").read_text())["measured"])
        view = f"{side}_wrist" if task == "sort" else "wrist"
        image = read_rgb(pose / f"{view}.png")
        aligned = align_wrist(image, q[0 if side == "left" else -1], task, side, model, station=station)
        save_rgb(folder / "wrist_preview.png", np.hstack([image, aligned]))
    check_arm_set(task, models)
    grid = export_map(front)
    meta = {"version": 2, "task": task, "wrists": models, "front_pose": camera.tolist(),
            "fitted_joints": JOINTS[:4] if models else []}
    extra = {}
    if station:
        # Sort is the acquisition geometry for both physical arms. Never
        # reinterpret the fit relative to the Lift or Stack priors.
        meta.update(version=3, setup="ta", front_pose=camera.tolist())
        if data["reference"] != "sort_B":
            raise ValueError("Expected Sort reference geometry for station acquisition")
        extra["single"] = front_grid(camera, "single")
    metadata = json.dumps(meta, allow_nan=False)
    with output.open("xb") as stream:
        np.savez_compressed(stream, metadata=metadata, front=grid, **extra)
    label = "TA station" if station else task
    print(f"Saved {label} profile to {output}. Wrist views: {list(models)}")


class Alignment:
    """Legacy task profile or shared station. Image projection takes raw degrees."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"]))
            self.front = archive["front"]
            self.station = meta["version"] == 3
            self.home = self.station and meta.get("setup") == "home"
            if self.home:
                if meta["task"] != "lift" or set(meta["wrists"]) != {"right"}:
                    raise ValueError("Invalid right-only home station")
                self.single = self.front
                self.spans = np.asarray(meta["spans"], float)
                if self.spans.shape != (5,) or not np.all((self.spans > 0) & (self.spans <= 4095)):
                    raise ValueError("Invalid home encoder spans")
            elif self.station:
                if meta.get("setup") != "ta" or meta.get("task") != "sort" or not meta.get("wrists"):
                    raise ValueError("Invalid TA station profile")
                self.single = archive["single"]
                if self.single.shape != (480, 640, 2) or self.single.dtype != np.float32 or not np.isfinite(self.single).all():
                    raise ValueError("Invalid single-arm front map")
        if (meta["version"] not in (1, 2, 3) or meta["task"] not in HOMES
                or self.front.shape != (480, 640, 2) or self.front.dtype != np.float32
                or not np.isfinite(self.front).all()):
            raise ValueError("Invalid camera alignment profile")
        self.front_pose = np.asarray(meta["front_pose"], float) if "front_pose" in meta else None
        if self.front_pose is not None and (self.front_pose.shape != (6,) or not np.isfinite(self.front_pose).all()):
            raise ValueError("Invalid front camera pose")
        self.task = meta["task"]
        self.wrists = meta["wrists"]
        check_arm_set(self.task, self.wrists)
        if meta["version"] >= 2 and meta.get("fitted_joints") != (list(JOINTS[:4]) if self.wrists else []):
            raise ValueError("Unexpected fitted joint order")
        for side, model in self.wrists.items():
            if self.home:
                for key, shape in (("mount",(4,4)), ("K",(3,3)), ("joint_delta_deg",(5,)), ("D",(5,))):
                    a = np.asarray(model[key],float)
                    if a.shape != shape or not np.isfinite(a).all():
                        raise ValueError(f"Invalid home {key}")
                report = meta["comparison"]
                if (report.get("improves_held_out_mean") is not True
                        or report["joints"] != list(JOINTS[:4])
                        or model["joint_delta_deg"] != [*report["fitted_deg"],0.]
                        or model["root_delta_world_mm"] != [0,0,0]):
                    raise ValueError("Invalid home correction")
            else:
                if "mount" in model or "K" in model:
                    raise ValueError("Unexpected home geometry in TA profile")
                check_wrist(self.task, side, model)
        label = meta["setup"] + " station" if self.station else self.task
        print(f"Loaded {label} alignment v{meta['version']} from {path}, wrists {list(self.wrists)}", flush=True)

    def fitted_angles(self, sides):
        """Absolute offsets in policy arm order. Empty profiles retain the policy prior."""
        expected = ("left_arm", "right_arm") if self.task == "sort" else ("right_arm",)
        if tuple(sides) != expected and not (self.station and tuple(sides) == ("right_arm",)):
            raise ValueError(f"{self.task} profile requires {expected}")
        if not self.wrists:
            return None
        return np.array([self.wrists[s.removesuffix("_arm")]["joint_delta_deg"][:4]
                         for s in sides], dtype=np.float32)

    def apply(self, task, images, degrees):
        if self.home and task == "sort":
            raise ValueError("Sort needs two arms. Home has only the right arm.")
        if task not in HOMES or (not self.station and task != self.task):
            raise ValueError(f"Selected {task} but camera profile is for {self.task}")
        aligned = dict(images)
        front = self.single if self.station and task != "sort" else self.front
        aligned["front"] = cv2.remap(images["front"], front, None, cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
        for side, model in self.wrists.items():
            if task != "sort" and side == "left":
                continue
            name = f"{side}_wrist" if task == "sort" else "wrist"
            aligned[name] = align_wrist(images[name], degrees[side + "_arm"], task, side, model, station=self.station)
        return aligned


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("target", help="Copy the supplied A4 checkerboard").add_argument("path", type=Path)
    sub.add_parser("aruco-target", help="Generate the legacy ArUco target (needs reportlab)").add_argument("path", type=Path)
    fit = sub.add_parser("fit-wrist", help="Fit the moving arm from a complete target scan")
    fit.add_argument("folder", type=Path)
    fit.add_argument("--verify", type=Path, help="Independent repeat scan folder for this task and arm")
    fit.add_argument("--horizontal-mm", type=float, help="Legacy ArUco ruler length from 0 to 140")
    fit.add_argument("--vertical-mm", type=float, help="Legacy ArUco ruler length from 0 to 140")
    sub.add_parser("compare", help="Compare tape fits and grid drift in pixels").add_argument(
        "folders", type=Path, nargs="+")
    sub.add_parser("export-map", help="Preview optional front alignment to ta_refined").add_argument(
        "folder", type=Path)
    export = sub.add_parser("export-policy", help="Create an optional MT-06 camera profile")
    export.add_argument("folder", type=Path, help="Front snapshot or scan folder")
    export.add_argument("--wrist", action="append", default=[], type=Path, help="Validated scan folder")
    export.add_argument("--output", type=Path, required=True, help="New .npz file")
    args = parser.parse_args()
    try:
        if args.command == "target":
            shutil.copyfile(Path(__file__).with_name("target.pdf"), args.path)
        elif args.command == "aruco-target":
            print_target(args.path)
        elif args.command == "fit-wrist":
            fit_wrist(args.folder, args.horizontal_mm, args.vertical_mm, args.verify)
        elif args.command == "compare":
            compare(args.folders)
        elif args.command == "export-policy":
            export_policy(args.folder, args.wrist, args.output)
        else:
            export_map(args.folder)
    except (OSError, ValueError, KeyError, ImportError, cv2.error) as exc:
        parser.error(str(exc))
