"""Read-only home positioning measurements. No controller, output targets or motor writes."""

import itertools
import xml.etree.ElementTree as ET
from collections import deque

import cv2 as cv
import numpy as np

from . import home_arm as arm
from .arm_limits import LIMITS

JOINTS = arm.geo.JOINTS
# Center of the accepted registration window. The optical aim can vary inside it.
TARGET = np.array(LIMITS.position.center, float)
TOL = np.array(LIMITS.position.tolerance, float)
TA_DIR = (
    arm.geo.ROOT
    / "guidance/track1_details/track1_reference_scripts/calibration/robot_joints"
)
TA_FILES = (
    "bi-follower_right",
    "bi-follower_left",
    "right-follower-arm",
    "left-follower-arm",
)
MAX_AGE = LIMITS.position.max_age_s
STABLE_S = LIMITS.position.stable_s


def profiles():
    home = arm.read(arm.bus.SNAPSHOT)["registers"]
    return {
        "home_right": home,
        **{key: arm.read(TA_DIR / f"eai-robot-{key}.json") for key in TA_FILES},
    }


def verify_limits(target=TARGET, tol=TOL):
    """Check the closed interval, in native degrees and jaw percent, on every rig."""
    from scripts.lift_episode import check_workspace
    from scripts.mt01_home_ta import ta

    if not np.isfinite([target, tol]).all() or np.any(tol < 0):
        raise ValueError("Invalid positioning interval")
    low, high = target - tol, target + tol

    def validate(label, lo, hi):
        bad = np.flatnonzero((low < lo) | (high > hi))
        if bad.size:
            raise ValueError(f"{label} excludes {', '.join(JOINTS[i] for i in bad)}")

    validate("TA console", *ta.SINGLE_LIMITS_DEG.T)
    limits = ET.parse(arm.geo.URDF)
    rad = np.array(
        [
            [
                float(limits.find(f"joint[@name='{name}']/limit").get(key))
                for name in JOINTS[:5]
            ]
            for key in ("lower", "upper")
        ]
    )
    lo, hi = np.degrees(rad)
    validate("URDF", np.r_[lo, 0], np.r_[hi, 100])
    shifts = {"home": np.r_[arm.settings()["manual_deg"], 0.0]}
    for side, options in arm.c.JOINT_HYPOTHESES.items():
        shifts.update({side + key: np.asarray(v) for key, v in options.items()})
    for (task, side), params in arm.c.WRIST.items():
        shifts[task + " " + side] = np.asarray(params[1])
    for key, delta in shifts.items():
        validate(key, np.r_[lo - delta, 0], np.r_[hi - delta, 100])
    result = {}
    for label, profile in profiles().items():
        span = []
        for i, joint in enumerate(JOINTS, 1):
            row = profile[joint]
            a, b = row["range_min"], row["range_max"]
            if (
                row["id"] != i
                or not 0 <= a < b <= 4095
                or row.get("drive_mode", 0) != 0
            ):
                raise ValueError(f"Unexpected {label} {joint} profile")
            if label == "home_right" and joint == "wrist_roll":
                # Restricted to travel actually observed on this arm (wiki/home_arm_params.md).
                mid = (a + b) / 2
                span.append(
                    (
                        (max(a, 1002) - mid) * 360 / 4095,
                        (min(b, 2572) - mid) * 360 / 4095,
                    )
                )
            elif joint == "gripper":
                span.append((0, 100))
            else:
                half = (b - a) * 180 / 4095
                span.append((-half, half))
        l, h = np.array(span).T
        validate(label, l, h)
        result[label] = np.minimum(low - l, h - high).tolist()
    for q in itertools.product(*zip(low, high, strict=True)):
        check_workspace(np.array(q))
    return result


class History:
    """Continuous torque-off observations only. Gaps invalidate a stable hold."""

    def __init__(self):
        self.rows = deque()

    def add(self, now, ticks):
        if self.rows and not 0 < now - self.rows[-1][0] <= MAX_AGE:
            self.rows.clear()
        self.rows.append((now, ticks))
        while len(self.rows) > 1 and self.rows[1][0] <= now - STABLE_S:
            self.rows.popleft()
        values = np.array([v for _, v in self.rows])
        return (
            now - self.rows[0][0] >= STABLE_S
            and np.ptp(values, axis=0).max() <= LIMITS.position.stable_ticks
        )


def ordered_grid(gray):
    """Identify both board axes from image handedness and the printed black end."""
    found, corners = cv.findChessboardCornersSB(
        gray, (9, 6), flags=cv.CALIB_CB_NORMALIZE_IMAGE | cv.CALIB_CB_EXHAUSTIVE
    )
    if not found:
        raise ValueError("Show all 54 inner corners in the wrist camera.")
    cells = corners.reshape(6, 9, 2).transpose(1, 0, 2).copy()
    # With the lens above the table, increasing table X,Y have negative
    # signed area in OpenCV pixels. Resolve the remaining 180 degrees by color.
    axes = np.stack((cells[-1, 0] - cells[0, 0], cells[0, -1] - cells[0, 0]))
    if np.linalg.det(axes) > 0:
        cells = cells[:, ::-1].copy()
    mid = (cells[:-1, :-1] + cells[1:, :-1] + cells[:-1, 1:] + cells[1:, 1:]) / 4
    values = cv.remap(gray, mid.astype(np.float32), None, cv.INTER_LINEAR).astype(float)
    white = np.indices(values.shape).sum(0) % 2 == 1
    contrast = np.median(values[white]) - np.median(values[~white])
    if abs(contrast) < LIMITS.wrist.contrast:
        raise ValueError("Checker polarity unclear. Check focus and lighting.")
    if contrast < 0:
        cells = cells[::-1, ::-1].copy()
    image_points = cells.reshape(-1, 2).astype(float)
    if np.any(image_points < LIMITS.wrist.border_px) or np.any(
        image_points > np.array(gray.shape[::-1]) - 1 - LIMITS.wrist.border_px
    ):
        raise ValueError("Move the grid away from the image boundary.")
    return image_points


def framing_margin(q, xyz, cfg):
    """Predicted inner-grid clearance in the undistorted view above the fingers."""
    t = arm.camera(q, cfg["manual_deg"], cfg)
    uv = arm.geo.project(t, xyz[[0, 5, 53, 48]], np.array(cfg["lens"]["K"]), None)
    return float(np.minimum(uv, [640, LIMITS.wrist.clear_height_px] - uv).min())


def framing_aim(xyz, cfg):
    """Suggest a pose with room for hand placement error, never a motor target."""
    # Stay one degree inside each angular boundary. Include the old aim so
    # a well-framed previous setup can still be recommended.
    axes = [
        np.linspace(mid - max(0, span - 1), mid + max(0, span - 1), n)
        for mid, span, n in zip(TARGET[:5], TOL[:5], (5, 3, 5, 3, 5), strict=True)
    ]
    candidates = (np.array([*angles, TARGET[5]]) for angles in itertools.product(*axes))
    old = np.array([-12.0, -54.0, 38.0, 89.0, 10.0, 22.0])
    return max(
        itertools.chain(
            [old, TARGET] if np.all(abs(old - TARGET) <= TOL) else [TARGET], candidates
        ),
        key=lambda q: framing_margin(q, xyz, cfg),
    ).copy()


def observe(bgr, xyz, q, cfg):
    """Solve sighting first. Joint readings enter only in the FK comparison."""
    k = np.array(cfg["lens"]["K"])
    if bgr.shape != (480, 640, 3) or xyz.shape != (54, 3):
        raise ValueError("Expected 640 x 480 USB image and 54 registered corners.")
    view = cv.undistort(bgr, k, np.array(cfg["lens"]["D"]), None, k)
    gray = cv.cvtColor(view, cv.COLOR_BGR2GRAY)
    goal = arm.camera(cfg.get("framing_aim", TARGET), cfg["manual_deg"], cfg)
    outline = arm.geo.project(goal, xyz[[0, 5, 53, 48]], k, None)
    cv.polylines(
        view, [np.rint(outline).astype(np.int32)], True, (230, 170, 0), 2, cv.LINE_AA
    )
    # Detection must use the unannotated image.
    try:
        uv = ordered_grid(gray)
        observed, rms = arm.geo.pose_from_board(xyz, uv, k, None)
        if (
            not np.isfinite(observed).all()
            or observed[2, 3] <= 0
            or not np.isfinite(rms)
        ):
            raise ValueError("Invalid optical pose.")
    except (ValueError, cv.error) as exc:
        return view, None, str(exc)
    for pt in uv:
        cv.drawMarker(
            view, tuple(np.rint(pt).astype(int)), (0, 245, 245), cv.MARKER_CROSS, 8, 1
        )
    cv.circle(view, tuple(np.rint(uv[0]).astype(int)), 5, (0, 255, 0), 2)
    result = {
        "corners": uv.tolist(),
        "camera_to_table_mm": observed.tolist(),
        "rms_px": float(rms),
    }
    if q is not None:
        predicted = arm.camera(q, cfg["manual_deg"], cfg)
        delta = observed[:3, 3] - predicted[:3, 3]
        turn = np.degrees(
            np.linalg.norm(cv.Rodrigues(predicted[:3, :3].T @ observed[:3, :3])[0])
        )
        result.update(
            fk_camera_to_table_mm=predicted.tolist(),
            delta_mm=delta.tolist(),
            distance_mm=float(np.linalg.norm(delta)),
            angle_deg=float(turn),
        )
    return view, result, ""


def compare(rows):
    if not rows:
        raise ValueError("No reference captures.")
    first = rows[0]

    # Subtract predicted change between poses before comparing repeated measurements.
    def rotation_error(row):
        return (
            np.array(row["camera_to_table_mm"])[:3, :3]
            @ np.array(row["fk_camera_to_table_mm"])[:3, :3].T
        )

    return [
        {
            "index": i + 1,
            "joint_change": (np.array(row["q"]) - first["q"]).tolist(),
            "camera_shift_mm": float(
                np.linalg.norm(
                    np.array(row["camera_to_table_mm"])[:3, 3]
                    - np.array(first["camera_to_table_mm"])[:3, 3]
                )
            ),
            "change_in_residual_mm": float(
                np.linalg.norm(np.array(row["delta_mm"]) - first["delta_mm"])
            ),
            "change_in_rotation_error_deg": float(
                np.degrees(
                    np.linalg.norm(
                        cv.Rodrigues(rotation_error(row) @ rotation_error(first).T)[0]
                    )
                )
            ),
        }
        for i, row in enumerate(rows)
    ]
