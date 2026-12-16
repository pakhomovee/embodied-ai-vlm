"""SO-101 Track 1 calibration. From mt06_b/ in the TA environment:

    export SO101_CALIB_DIR="$HOME/ta-calibration"
    python ../robot_console/scripts/robot_console.py calibrate.py --no-normalized

STATIONARY (default). Select task, cameras, follower ports and saved IDs.
Confirm home and permission to record. Use Check readiness only. Inspect
overlay.png. Cyan should follow the tape centers, right arm at image left.
A check creates one snapshot folder. To rehearse with the bundled Lift video:

    python ../robot_console/scripts/robot_console.py calibrate.py --simulate --headless --operation check --no-normalized

MOTION (opt in). Use the A4 target, or regenerate it with the target command
(requires reportlab only for generation). Measure both 0 to 140 rulers in mm,
then cut along the dashed line. Close the stationary console and relaunch:

    SO101_SCAN=right python ../robot_console/scripts/robot_console.py calibrate.py --no-normalized

For Sort, scan one side at a time. Relaunch with SO101_SCAN=left for the left
arm. Clear objects and cables. With the robot stopped, place the sheet in the
active arm's taped zone, ARM EDGE toward the bases. Verify the starting pose,
finger clearance and stop procedure with the TA. Check readiness and inspect
the overlay before Run policy. Keep clear. Esc stops new commands and torque
may remain on. The arm should lift, visit nine views, then hold its start
target. Wait for the console to finish. Only the Run folder has pose-01..09.

OFFLINE. Replace RUN and REPEAT with scan folders, H and V with measured mm.

    python calibrate.py fit-wrist RUN --horizontal-mm H --vertical-mm V --verify REPEAT
    python calibrate.py compare RUN REPEAT
    python calibrate.py export-map RUN

Omit --verify for a single scan. Repeat with the same arm, sheet and task.
A passing fit improves median and p95 table error over ta_refined, with p95
under 3 mm. These are camera-to-pattern errors, not physical grasp accuracy.
Check calibration.json and wrist_fit.json. The joint and optical corrections
are a coupled simulator fit, never motor calibration. The optional front_map.npy
is for cv2.remap at z=15 mm only. No corrections are applied automatically.
The A/B/C table compares whole joint vectors under common camera assumptions.
Use it to check geometry, not to select policy offsets from pixel error alone.
Switch to the evaluation policy and remove the target before actual trials.
"""

import argparse
import json
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np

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


def overlay(rgb, pose, cubes):
    image = rgb.copy()
    cyan = (0, 235, 255)

    def draw_line(start, end):
        points = project(np.linspace(start, end, 100), pose)
        cv2.polylines(image, [np.rint(points).astype(np.int32)], False, cyan, 2, cv2.LINE_AA)

    def label(text, x, y):
        for color, width in [((0, 0, 0), 4), ((255, 255, 255), 1)]:
            cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .5, color, width, cv2.LINE_AA)

    for x in BARS:
        draw_line([x, RAILS[0], 0], [x, RAILS[-1], 0])
    for y in RAILS:
        draw_line([0 if y in RAILS[1:3] else BARS[0], y, 0], [BARS[1], y, 0])
    label("RIGHT ARM", 12, 24)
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


def calibrate(folder, rgb, task):
    view = "sort_B" if task == "sort" else "single"
    prior = reference_pose(view)
    pose, quality = fit_front(rgb, prior)
    cubes = cube_estimates(rgb, pose)
    save_rgb(folder / "overlay.png", overlay(rgb, pose, cubes))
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
        "tape_fit": quality,
        "max_grid_shift_from_reference_px": float(change.max()),
        "approximate_cube_centers": cubes,
    }
    save_json(folder / "calibration.json", result)
    print(f"Tape fit p95 {quality['p95_mm']:.2f} mm. Max grid shift from {view} "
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


class Scan:
    """Advance once per fresh policy call. No sleeping or hardware access."""

    def __init__(self, task, side, state, folder):
        if side not in ("right", "left") or (side == "left" and task != "sort"):
            raise ValueError("SO101_SCAN must be right, or left with Sort.")
        if np.any(np.abs(state - HOMES[task]) > [5, 5, 5, 5, 6, 5]):
            raise ValueError("Outside scan start tolerance. Verify degree mode and home with the TA.")
        self.side = side
        self.index = 0 if side == "left" else -1
        self.folder = folder
        if np.any(np.abs(state[:, :5]) > [110, 100, 97, 95, 158]):
            raise ValueError("Home readings outside console joint limits.")
        self.model = wrist_model(task, side, np.zeros(11))
        self.target = state.astype(float)
        self.check_height(self.target)
        home = self.target[self.index, :5].copy()
        raised = home.copy()
        raised[2] -= 12
        self.path = [raised, *VIEWS, raised, home]
        self.stage = 0
        self.start = self.last = time.monotonic()
        self.still_since = None
        self.at_target = None
        print(f"Scan armed for {task} {side}. Keep the workspace clear.", flush=True)

    def check_height(self, state):
        # Approximate near-closed fingertip envelope from the TA meshes.
        # A sanity check under the demo model, not collision detection.
        p, r = gripper_pose(state[self.index], self.side, self.model)
        x, y, z = r[2]
        lower = p[2] + min(-19*x, 30*x) - 8*abs(y) - 106*abs(z)
        if lower < 5:
            raise RuntimeError("Low estimated fingertip clearance. Stop and check the setup with the TA.")

    def advance(self, measured, images):
        now = time.monotonic()
        elapsed = now - self.last
        self.last = now
        self.check_height(measured)
        error = np.abs(measured - self.target)
        if np.any(error > [5, 5, 5, 5, 6, 6]):
            raise RuntimeError("Scan stopped. Excessive joint tracking error.")
        if self.stage == len(self.path):
            return self.target.ravel().copy()
        if elapsed > .5 or now - self.start > 40:
            raise RuntimeError("Scan stopped. Timing gap or insufficient time to finish.")
        current = self.target[self.index, :5]
        delta = self.path[self.stage] - current
        distance = np.max(np.abs(delta))
        if distance > 1e-6:
            # Common interpolation fraction preserves the planned joint path.
            current += delta * min(1., .75 / distance, 18 * elapsed / distance)
            self.check_height(self.target)
        else:
            if self.at_target is None:
                self.at_target = now
            if now - self.at_target > 2.5:
                raise RuntimeError("Scan stopped. Pose failed to settle.")
            if self.still_since is None or np.max(np.abs(measured[:, :5] - self.anchor)) > .45:
                self.still_since = now
                self.anchor = measured[:, :5].copy()
            if now - self.still_since >= .55 and np.max(error[:, :5]) < 3:
                if 1 <= self.stage <= len(VIEWS):
                    sample = self.folder / f"pose-{self.stage:02d}"
                    sample.mkdir()
                    for name, rgb in images.items():
                        save_rgb(sample / f"{name}.png", rgb)
                    save_json(sample / "state.json", {
                        "side": self.side, "elapsed_s": now - self.start,
                        "measured": measured.tolist(), "requested": self.target.tolist(),
                    })
                    print(f"Saved {sample}", flush=True)
                self.stage += 1
                self.at_target = self.still_since = None
                if self.stage == len(self.path):
                    print(f"Scan complete. Holding start target. Data in {self.folder}", flush=True)
        return self.target.ravel().copy()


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

        now = datetime.now(UTC)
        root = Path(os.environ.get("SO101_CALIB_DIR", "outputs/calibration")).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        folder = Path(mkdtemp(prefix=f"{task}-{now:%Y%m%d-%H%M%S}-", dir=root))
        print(f"Calibration folder {folder}", flush=True)
        for name in views:
            save_rgb(folder / f"{name}.png", images[name])
        save_json(folder / "capture.json", {
            "captured_utc": now.isoformat(), "task": task, "prompt": prompt,
            "joint_order": JOINTS, "first_five_units": "normalized" if self.normalized else "degrees",
            "gripper_units": "percent", "state": {s: v.tolist() for s, v in state.items()},
            # The TA console does not supply these scales for normalized Lift.
            "degrees_per_native_unit": self.scales,
        })
        try:
            pose = calibrate(folder, images["front"], task)
        except ValueError as exc:
            raise RuntimeError(f"Calibration failed. {exc} Raw snapshot in {folder}") from exc
        if side:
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
    expected = [250, 121 if side == "right" else 479]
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


def solve_wrist(task, side, train, fixed_joints=None):
    """Regularized multi-view reprojection fit, with robust corner weights."""
    # A single plane and a small sweep do not fully separate base, joint and
    # lens errors. Anchor the base and penalize deviations from the demo fit.
    sigma = np.array([1.5]*4 + [3.]*3 + [3.]*3 + [40.])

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
        if np.max(np.abs(delta / sigma)) > 4:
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
    scale = np.array([horizontal, vertical]) / 140
    if not np.all((scale >= .8) & (scale <= 1.07)):
        raise ValueError("Check both 0 to 140 ruler lengths in mm. Reprint closer to actual size.")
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
        if np.max(np.abs(q[:5] - VIEWS[number-1])) > 3:
            raise ValueError(f"Unexpected joint readings in {directory}")
        name = f"{side}_wrist" if task == "sort" else "wrist"
        tags = markers(read_rgb(directory / f"{name}.png"))
        if len(tags) < 2:
            print(f"Skipping {directory.name}, fewer than two wrist markers.")
            continue
        center, rot, ratio, count = locate_board(read_rgb(directory / "front.png"), pose, side, scale)
        if abs(ratio - 1) > .04:
            raise ValueError("Print scale disagrees with the front camera. Verify both ruler measurements.")
        registrations.append((center, rot))
        local = np.vstack([tag_xy(i, scale) for i in tags])
        samples[number] = (q, local[:, ::-1], np.vstack(list(tags.values())))
        print(f"{directory.name}   {count} front tags   {len(tags)} wrist tags")
    if len(samples) < 7:
        raise ValueError("Need at least seven usable views. Check exposure, focus and target position.")
    centers, rotations = map(np.array, zip(*registrations))
    center = np.median(centers, axis=0)
    angle = np.arctan2(rotations[:, 1, 0], rotations[:, 0, 0])
    yaw = np.median(angle)
    if np.max(np.linalg.norm(centers - center, axis=1)) > 2.5 or np.max(np.abs(angle - yaw)) > .025:
        raise ValueError("Board registration changed during the scan. Secure the target and check camera stability.")
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    for number, (q, local, uv) in samples.items():
        samples[number] = (q, np.c_[local @ rot.T + center, np.zeros(len(local))], uv)

    return task, side, center, samples


def fit_wrist(folder, horizontal, vertical, verify=None):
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
    result = {"task": task, "side": side, "measured_rulers_mm": [horizontal, vertical],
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
        print(f"{folder.name}   tape p95 {data['tape_fit']['p95_mm']:.2f} mm   "
              f"max shift vs first {drift:.2f} px   "
              f"vs {data['reference']} {data['max_grid_shift_from_reference_px']:.2f} px")


def export_map(folder):
    """Offline, destination-to-source cv2.remap at the cube mid-height."""
    data, pose = load_pose(folder)
    prior = reference_pose(data["reference"])
    pixels = np.indices((480, 640)).reshape(2, -1)[::-1].T
    xy = intersect(rays(pixels), prior, z_mm=15)
    source = project(np.c_[xy, np.full(len(xy), 15.)], pose)
    grid = source.reshape(480, 640, 2).astype(np.float32)
    front = cv2.imread(str(folder / "front.png"))
    if front is None:
        raise ValueError("Missing front.png")
    aligned = cv2.remap(front, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    save_rgb(folder / "aligned.png", cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB))
    np.save(folder / "front_map.npy", grid)
    print(f"Saved aligned.png and front_map.npy in {folder}. "
          "Approximation at z = 15 mm only. Inspect for parallax and border stretching.")
    return grid


def wrist_transform(q, task, side, fitted):
    """Map reference pixels to captured pixels on the cube mid-height plane."""
    reference = wrist_model(task, side, np.zeros(11))
    origin, axes = wrist_pose(q, side, reference)
    source, source_axes = wrist_pose(q, side, fitted)

    def intrinsic(model):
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
        value = np.asarray(model[key], dtype=float)
        if value.shape != np.shape(base) or not np.isfinite(value).all():
            raise ValueError(f"Invalid wrist parameter {key}")
    if model["wrist_focal_px"] <= 0:
        raise ValueError("Invalid wrist focal length")


def align_wrist(image, q, task, side, model):
    transform = wrist_transform(q, task, side, model)
    return cv2.warpPerspective(
        image, transform, (640, 480), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE)


def export_policy(front, wrists, output):
    """Write an explicit task-specific camera profile. No images or motor settings."""
    data, _ = load_pose(front)
    task = data["task"]
    if task not in HOMES or not 0 <= data["tape_fit"]["p95_mm"] <= 4:
        raise ValueError("Invalid task or front tape fit")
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
        aligned = align_wrist(image, q[0 if side == "left" else -1], task, side, model)
        save_rgb(folder / "wrist_preview.png", np.hstack([image, aligned]))
    grid = export_map(front)
    metadata = json.dumps({"version": 1, "task": task, "wrists": models}, allow_nan=False)
    with output.open("xb") as stream:
        np.savez_compressed(stream, metadata=metadata, front=grid)
    print(f"Saved {task} camera profile to {output}. Wrist views: {list(models)}")


class Alignment:
    """Optional image-only correction. Input q is in raw follower degrees."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"]))
            self.front = archive["front"]
        if (meta["version"] != 1 or meta["task"] not in HOMES
                or self.front.shape != (480, 640, 2) or self.front.dtype != np.float32
                or not np.isfinite(self.front).all()):
            raise ValueError("Invalid camera alignment profile")
        self.task = meta["task"]
        self.wrists = meta["wrists"]
        for side, model in self.wrists.items():
            check_wrist(self.task, side, model)
        print(f"Loaded {self.task} camera alignment from {path}, wrists {list(self.wrists)}", flush=True)

    def apply(self, task, images, degrees):
        if task != self.task:
            raise ValueError(f"Selected {task} but camera profile is for {self.task}")
        aligned = dict(images)
        aligned["front"] = cv2.remap(images["front"], self.front, None, cv2.INTER_LINEAR,
                                     borderMode=cv2.BORDER_REPLICATE)
        for side, model in self.wrists.items():
            name = f"{side}_wrist" if task == "sort" else "wrist"
            aligned[name] = align_wrist(images[name], degrees[side + "_arm"], task, side, model)
        return aligned


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("target", help="Generate the A4 target (needs reportlab)").add_argument("path", type=Path)
    fit = sub.add_parser("fit-wrist", help="Fit the moving arm from a complete target scan")
    fit.add_argument("folder", type=Path)
    fit.add_argument("--verify", type=Path, help="Independent repeat scan folder for this task and arm")
    fit.add_argument("--horizontal-mm", type=float, required=True, help="Physical length from 0 to 140")
    fit.add_argument("--vertical-mm", type=float, required=True, help="Physical length from 0 to 140")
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
