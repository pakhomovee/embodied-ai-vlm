"""Supervised home checkerboard sweep in the Track 1 console. No policy weights."""

import itertools
import subprocess
import tempfile
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from console.mt06_b import home_arm as arm
from scripts import mt01_home_ta as mac
from scripts.home_motor_check import require
from scripts.lift_episode import HI, LO, check_workspace
from scripts.lift_reset_path import clearance, heights

from . import position as pos
from .arm_limits import LIMITS, snapshot, warnings_for

SPEED = LIMITS.drive.velocity_raw
LIMIT = LIMITS.drive.torque_raw
SCAN = LIMITS.scan
START_CHECK = LIMITS.start
FOLD = LIMITS.folded
WRIST = LIMITS.wrist
FRONT = LIMITS.front
SPACE = LIMITS.workspace

ta = mac.ta
TASK = ta.TASKS["lift"]
SIDE = "right_arm"
MAX_WRIST_ROTATION_ERROR_DEG = WRIST.angle_deg
START = np.array(START_CHECK.target, float)
TOL = np.array(START_CHECK.tolerance, float)
CENTER = [-4, -67, 64, 73, 0]
# Same center approached before and after the roll pair. Other views vary
# shoulder and elbow independently to reduce their parameter correlation.
VIEWS = np.array(
    [
        [-4, -75, 71, 68, 0],
        [-9, -70, 64, 74, 0],
        CENTER,
        [*CENTER[:4], -12],
        [*CENTER[:4], 12],
        CENTER,
        [-7, -58, 58, 72, 0],
        [-2, -50, 52, 77, 0],
        [3, -55, 55, 77, 0],
        [2, -65, 64, 76, 0],
        [-4, -70, 68, 70, 0],
        [-4, -75, 71, 68, 0],
    ],
    float,
)
PORTS = {"left_wrist": "Unused", "front": mac.FRONT, "right_wrist": mac.DEVICE}


def bounds(q, bias):
    require(q.shape == (6,) and np.isfinite(q).all(), "Invalid arm reading")
    check_workspace(q)
    for shift in (0, bias):
        require(
            min(heights(q + shift)) >= SPACE.jaw_mm,
            "Low modeled jaw clearance. Stop and inspect the setup.",
        )


def reset_plan(q, cfg):
    """Move from a supported in-workspace pose to the scan start, keeping jaw travel fixed."""
    bias = np.r_[cfg["manual_deg"], 0.0, 0.0]
    require(q.shape == (6,) and np.isfinite(q).all(), "Invalid Reset reading")
    outside = np.flatnonzero((q[:5] < LO[:5]) | (q[:5] > HI[:5]))
    if outside.size:
        details = ", ".join(
            f"{ta.JOINTS[i].replace('_', ' ')} {q[i]:.1f}° (allowed {LO[i]:g}° to {HI[i]:g}°)"
            for i in outside
        )
        raise RuntimeError(
            f"Reset blocked. No motion commanded. {details}. "
            "Disconnect motor power before repositioning. Use Check readiness to recheck."
        )
    require(
        abs(q[5] - START[5]) <= TOL[5],
        "Reset requires the jaw inside the configured start interval.",
    )
    try:
        bounds(q, bias)
    except RuntimeError as exc:
        raise RuntimeError(
            f"Reset blocked at {q.round(1)}. {exc} Use a supported start with power disconnected."
        ) from exc
    # Elbow tracking must be demonstrated first. Then approach in two segments
    # to retain the stage timeout on longer moves. Recheck all interpolated poses.
    probe = q.copy()
    probe[2] -= SCAN.probe_deg
    goal = START.copy()
    goal[5] = q[5]
    targets = np.array([probe, (probe + goal) / 2, goal])
    path = np.vstack([q, targets])
    for a, b in itertools.pairwise(path):
        steps = max(1, int(np.ceil(max(abs(b - a)) / SPACE.sample_deg)))
        for row in np.linspace(a, b, steps + 1):
            check_workspace(row)
    margin = clearance(path, bias)
    require(
        min(v["min_mm"] for v in margin.values()) >= SPACE.path_mm,
        f"Reset blocked. Modeled jaw clearance below {SPACE.path_mm:g} mm. {margin}",
    )
    plan(goal, cfg)
    return targets, margin


def verify_sighting(image, q, xyz, cfg):
    _, row, msg = pos.observe(image, xyz, q, cfg)
    require(row is not None, f"Need all 54 wrist corners. {msg}")
    require(
        row["rms_px"] < WRIST.rms_px
        and row["distance_mm"] <= WRIST.translation_mm
        and row["angle_deg"] <= MAX_WRIST_ROTATION_ERROR_DEG,
        f"Wrist check failed. RMS {row['rms_px']:.3f} px (need <{WRIST.rms_px:g}), "
        f"translation {row['distance_mm']:.2f} mm (max {WRIST.translation_mm:g}), "
        f"rotation {row['angle_deg']:.3f}° (max {MAX_WRIST_ROTATION_ERROR_DEG:g}°). Repeat --position and save two new references.",
    )
    return row


def check_saved_front(cfg, frame):
    """Measure drift against the accepted overhead photo without fitting a new grid."""
    path = Path(cfg["board_folder"]) / "front.png"
    before = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
    after = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    require(
        before is not None and before.shape == after.shape,
        "Missing saved iPhone photo or changed camera resolution.",
    )
    uv = np.asarray(cfg["board_pixels"], np.float32)
    require(
        uv.shape == (54, 2) and np.isfinite(uv).all(), "Invalid saved board pixels."
    )
    # Track each registered corner both ways. Occluded points generally
    # fail the return trip or have a large local brightness mismatch.
    options = {"winSize": (19, 19), "maxLevel": 1}
    live, found, error = cv.calcOpticalFlowPyrLK(before, after, uv, None, **options)
    back, returned, _ = cv.calcOpticalFlowPyrLK(after, before, live, None, **options)
    visible = (
        (found.ravel() == 1)
        & (returned.ravel() == 1)
        & (error.ravel() < FRONT.patch_error)
        & (np.linalg.norm(back - uv, axis=1) < FRONT.return_px)
    )
    count = int(visible.sum())
    cells = np.argwhere(visible.reshape(9, 6))
    require(
        count >= FRONT.min_matches
        and np.all(np.ptp(cells, axis=0) >= FRONT.span_cells),
        f"Only {count}/54 reliable iPhone matches. Need {FRONT.min_matches} spread across the saved grid.",
    )
    shift = float(
        np.percentile(np.linalg.norm(live[visible] - uv[visible], axis=1), 95)
    )
    summary = f"Saved iPhone photo: {count}/54 matched, P95 shift {shift:.2f} px."
    require(
        shift <= FRONT.shift_px,
        summary + f" Check the sheet and camera (limit {FRONT.shift_px:g} px).",
    )
    print(summary, flush=True)
    return count, shift


def position_session(session, bar, reference_indices=None):
    from .position_ui import saved_sheet

    pos.verify_limits()
    folder, (xyz, uv) = saved_sheet(session, bar)
    cfg = arm.settings()
    saved = arm.read(session / "settings.json")
    require(
        all(saved[key] == value for key, value in cfg.items()),
        "Home calibration changed. Repeat position registration.",
    )
    cfg.update(
        board_pixels=uv.tolist(),
        board_xyz_mm=xyz.tolist(),
        bar_mm=bar,
        position_session=str(session.resolve()),
        board_folder=str(folder),
    )
    if "front_profile" in saved:
        cfg["front_profile"] = saved["front_profile"]
    arm.check_board(uv, arm.c.read_rgb(folder / "front.png"), bar, cfg=cfg)
    rows = []
    indices = reference_indices or saved.get("scan_reference_indices", [1, 2])
    require(len(indices) == 2 and indices[1] == indices[0] + 1 and indices[0] >= 1,
            "Expected two consecutive positioning references.")
    for index in indices:
        path = session / f"reference-{index:02d}"
        sample = arm.read(path / "measurement.json")
        q = np.asarray(sample["q"], float)
        require(
            sample["read_only"]
            and sample["operator_support_confirmed"]
            and q.shape == (6,)
            and np.all(abs(q - pos.TARGET) <= pos.TOL),
            "Expected two supported home positioning references.",
        )
        image = cv.cvtColor(arm.c.read_rgb(path / "wrist.png"), cv.COLOR_RGB2BGR)
        row = verify_sighting(image, q, xyz, cfg)
        rows.append(dict(row, q=q))
    repeat = pos.compare(rows)[-1]
    require(
        max(abs(rows[1]["q"] - rows[0]["q"])) <= LIMITS.position.repeat_native
        and repeat["camera_shift_mm"] <= LIMITS.position.repeat_mm
        and repeat["change_in_rotation_error_deg"] <= LIMITS.position.repeat_deg,
        "Repeat two stationary captures without repositioning.",
    )
    cfg["position_start"] = rows[-1]["q"].tolist()
    cfg["position_residual"] = rows[-1]["delta_mm"]
    return cfg, xyz, uv


def start_window(cfg):
    if "position_start" in cfg:
        return np.asarray(cfg["position_start"]), np.full(6, START_CHECK.saved_native)
    return START, TOL


def plan(q, cfg):
    bias = np.r_[cfg["manual_deg"], 0.0, 0.0]
    start, tol = start_window(cfg)
    direct = "position_start" in cfg
    if direct:
        require(
            np.all(abs(q - pos.TARGET) <= pos.TOL) and np.all(abs(q - start) <= tol),
            f"Outside saved position. Measured {q.round(2)}. Repeat the position assistant.",
        )
    else:
        require(
            np.all(abs(q - start) <= tol),
            f"Outside supported scan start. Measured {q.round(1)}. Expected {START} +/- {TOL}. Use Reset from a supported pose.",
        )
    bounds(q, bias)
    probe = q.copy()
    probe[2] -= SCAN.probe_deg
    views = VIEWS
    if cfg.get("ta_scan"):
        require(direct, "TA views require a saved home position")
        # A lab-style 12 degree elbow departure can exceed the home travel.
        # Keep the short home departure and reverse it on the return.
        views = arm.c.VIEWS
    elif direct:
        # Gradual transitions to the roll pair, then return via the near views.
        views = np.array(
            [
                q[:5],
                [-10, -54, 45, 84, 6],
                [-7, -58, 58, 72, 0],
                CENTER,
                [*CENTER[:4], -10],
                [*CENTER[:4], 10],
                CENTER,
                [2, -65, 64, 76, 0],
                [3, -55, 55, 77, 0],
                [-2, -50, 52, 77, 0],
                [-10, -54, 45, 84, 6],
                q[:5],
            ]
        )
    require(len(views) == view_count(cfg), "Unexpected scan length")
    captures = np.c_[views, np.full(len(views), q[5])]
    targets = (
        np.vstack([probe, captures])
        if direct and not cfg.get("ta_scan")
        else np.vstack([probe, captures, probe, q])
    )
    for row in targets:
        bounds(row, bias)
    margin = clearance(np.vstack([q, targets]), bias)
    require(
        min(v["min_mm"] for v in margin.values()) >= SPACE.path_mm,
        "Insufficient modeled clearance on scan path.",
    )
    if cfg.get("ta_scan"):
        preview = HomeTASweep(q, targets, cfg, 0.0)
        for row in targets:
            preview.check_height(row[None])
    return targets, margin


# Measured home_right stationary reading, ta-rpii_79t/rest-uf5u0135.
# This is a recognition window only. Never command these folded angles.
FOLDED = np.array([-6.373626, -103.912086, 96.219780, 73.406593, -7.076923, 22.635889])
REST_TOL = np.array(FOLD.tolerance)


def unfold_plan(q, cfg):
    """Dedicated, supervised departure from the measured fold, before normal Reset."""
    require(
        q.shape == (6,) and np.all(abs(q - FOLDED) <= REST_TOL),
        "Outside the measured home_right fold. No automatic unfolding from an unknown pose.",
    )
    bias = np.r_[cfg["manual_deg"], 0.0, 0.0]
    require(
        np.allclose(bias, [8.34070656, -4.3, -5.1, -0.8, 0, 0], atol=0.001),
        "Home calibration changed. Re-evaluate the folded path.",
    )
    probe = q.copy()
    probe[2] -= SCAN.probe_deg
    raised = q.copy()
    raised[2] = 76.0
    entry = raised.copy()
    entry[1] = -88.0
    # In the initial folded segment the native zero predicts penetration
    # even at rest. Require physical clearance before arming, then use both
    # models for *relative* clearance. Both jaws must rise at every step.
    initial = []
    for delta in (np.zeros(6), bias):
        z = np.array([heights(x + delta) for x in np.linspace(q, raised, 100)])
        require(
            np.isfinite(z).all() and np.all(np.diff(z, axis=0) > 0),
            "Elbow path does not lift both jaws.",
        )
        initial.append(z[0].tolist())
    require(min(initial[1]) >= FOLD.rest_mm, "Insufficient fitted clearance at rest.")
    bridge = clearance([raised, entry], bias)
    require(
        min(x["min_mm"] for x in bridge.values()) >= SPACE.path_mm,
        "Insufficient shoulder path clearance.",
    )
    tail, margin = reset_plan(entry, cfg)
    return np.vstack([probe, raised, entry, tail]), {
        "initial_jaw_models_mm": initial,
        "shoulder": bridge,
        "reset": margin,
    }


def departure_bounds(q, origin, index, bias):
    """Until entry, only one axis may move. Check feedback as well as requests."""
    require(q.shape == (6,) and np.isfinite(q).all(), "Invalid departure feedback")
    # Readings must stay strictly inside the stored shoulder and elbow stops.
    ticks = q[1:3] * 4095 / 360 + [2066, 1870.5]
    require(
        ticks[0] > 875 + FOLD.lift_margin_ticks
        and ticks[1] < 2969 - FOLD.elbow_margin_ticks,
        "Approaching a folded joint stop",
    )
    require(
        max(abs((q - origin)[[0, 3, 4, 5]])) < FOLD.passive_native,
        "Unexpected pan, wrist or jaw motion",
    )
    if index < 2:
        require(
            abs(q[1] - origin[1]) < FOLD.lift_drift_deg
            and 76.0 - FOLD.elbow_undershoot_deg
            <= q[2]
            <= origin[2] + FOLD.elbow_reverse_deg,
            "Unexpected motion during elbow lift",
        )
        for delta in (np.zeros(6), bias):
            require(
                np.all(
                    np.subtract(heights(q + delta), heights(origin + delta))
                    >= -FOLD.drop_mm
                ),
                "Jaw descended during elbow lift",
            )
        require(min(heights(q + bias)) >= FOLD.moving_mm, "Fitted jaw clearance lost")
    else:
        require(
            abs(q[2] - 76.0) < FOLD.bridge_deg
            and origin[1] - FOLD.lift_drift_deg <= q[1] <= -88.0 + FOLD.bridge_deg,
            "Unexpected motion during shoulder approach",
        )
        require(
            min(heights(q)) >= SPACE.path_mm
            and min(heights(q + bias)) >= SPACE.path_mm,
            "Insufficient clearance",
        )


def view_count(cfg):
    return len(arm.c.VIEWS if cfg.get("ta_scan") else VIEWS)


class HomeTASweep(arm.c.Trajectory):
    """TA scan coordinator with home_right geometry, fresh frames and deferred disk I/O."""

    feedback_paced = False
    resetting = False
    side = "right"
    index = 0

    def __init__(self, q, targets, cfg, now):
        self.bias = np.r_[cfg["manual_deg"], 0.0, 0.0]
        self.model = dict(
            root_delta_world_mm=[0.0, 0.0, 0.0], joint_delta_deg=self.bias[:5]
        )
        self.frames = []
        self.front_frames = []
        self.done = False
        self.initial_elbow = float(q[2])
        self.start_path(q[None], targets[:, :5], now)

    def check_height(self, state):
        bounds(state[0], self.bias)
        super().check_height(state)

    def advance(self, q, stamp, image, now):
        require(
            not self.done and 0 <= now - stamp <= LIMITS.console.camera_age_s,
            "Stale wrist image or scan finished",
        )
        ta.log_run(
            "calibration_tracking",
            stage=self.stage + 1,
            elapsed_s=now - self.start,
            measured=q.tolist(),
            commanded=self.target[0].tolist(),
            error=(self.target[0] - q).tolist(),
            paced_updates=self.paced_updates,
        )
        probing = self.stage == 0
        target = self.step(q[None], (stamp, image), now)
        if probing and self.stage == 1:
            moved = self.initial_elbow - float(q[2])
            requested = self.initial_elbow - float(self.path[0][2])
            ta.log_run("home_elbow_probe", requested_deg=requested, measured_deg=moved)
        return target

    def capture_view(self, measured, images, now):
        stamp, image = images
        self.frames.append(
            (measured[0].copy(), image.copy(), self.target[0].copy(), stamp)
        )

    def finished(self):
        self.done = True


class Sweep:
    """One bounded target per TA command. No catch-up after delays."""

    def __init__(self, q, targets, cfg, now, *, resetting=False, unfolding=False):
        require(not unfolding or resetting, "Unfolding is only available during Reset")
        self.unfolding = unfolding
        self.origin = q.copy()
        self.resetting = resetting
        self.bias = np.r_[cfg["manual_deg"], 0.0, 0.0]
        self.goal = q.astype(float).copy()
        self.targets = targets
        self.start = self.last = self.stage_start = now
        self.anchor = None
        self.index = 0
        self.frames = []
        self.front_frames = []
        self.done = False
        self.lag_since = np.full(6, np.nan)

    def advance(self, q, stamp, image, now):
        require(
            not self.done
            and 0 <= now - self.last <= SCAN.max_gap_s
            and now - self.start < SCAN.timeout_s,
            "Scan timing stop",
        )
        require(0 <= now - stamp < SCAN.wrist_age_s, "Stale wrist image")
        departing = self.unfolding and self.index < 3
        if departing:
            departure_bounds(q, self.origin, self.index, self.bias)
        else:
            bounds(q, self.bias)
        dt = now - self.last
        self.last = now
        require(
            now - self.stage_start
            < (FOLD.stage_timeout_s if departing else SCAN.stage_timeout_s),
            "Scan pose timeout",
        )
        error = abs(q - self.goal)
        lag = error > SCAN.lag_native
        self.lag_since[~lag] = np.nan
        self.lag_since[lag & np.isnan(self.lag_since)] = now
        duration = np.where(lag, now - self.lag_since, 0.0)
        # Compare feedback to the previous command before advancing the goal.
        ta.log_run(
            "calibration_tracking",
            stage=self.index + 1,
            elapsed_s=now - self.start,
            measured=q.tolist(),
            commanded=self.goal.tolist(),
            error=(self.goal - q).tolist(),
            lag_s=duration.tolist(),
        )
        for mask, reason in (
            (error > SCAN.abort_native, "Excessive tracking error"),
            (duration > SCAN.stall_s, "Joint tracking stalled"),
        ):
            if np.any(mask):
                details = []
                for i in np.flatnonzero(mask):
                    unit = "%" if ta.JOINTS[i] == "gripper" else "°"
                    details.append(
                        f"{ta.JOINTS[i]} measured {q[i]:.3f}{unit}, "
                        f"commanded {self.goal[i]:.3f}{unit}, lag {duration[i]:.3f} s"
                    )
                raise RuntimeError(reason + ". " + " / ".join(details))
        goal = self.targets[self.index]
        diff = goal - self.goal
        distance = max(abs(diff))
        if distance > 1e-7:
            if error.max() < SCAN.advance_native:
                step = min(distance, SCAN.max_step_deg, dt * SCAN.speed_deg_s)
                self.goal += diff * (step / distance)
                if departing:
                    departure_bounds(self.goal, self.origin, self.index, self.bias)
                else:
                    bounds(self.goal, self.bias)
        elif error.max() > SCAN.settle_native:
            self.anchor = None
        elif self.anchor is None or max(abs(q - self.anchor)) > SCAN.still_native:
            self.anchor = q.copy()
            self.since = now
        elif (
            now - self.since >= SCAN.settle_s
            and stamp >= self.since + SCAN.capture_delay_s
        ):
            if not self.resetting and 1 <= self.index <= len(VIEWS):
                self.frames.append((q.copy(), image.copy(), self.goal.copy(), stamp))
            self.anchor = None
            self.index += 1
            self.stage_start = now
            self.done = self.index == len(self.targets)
        return self.goal.copy()


def capture(path, _fmt, latest, stop):
    if path == "Unused":
        return
    size = (1280, 720, "nv12") if path == mac.FRONT else (640, 480, "uyvy422")
    # Reopen an exited or frozen FFmpeg stream. Never carry the previous
    # frame across a disconnect. A moving sweep still fails on stale data.
    while not stop.is_set():
        video = arm.LocalVideo(path, *size, single_thread_output=True)
        try:
            opened = time.monotonic()
            while not stop.wait(0.005) and video.process.poll() is None:
                frame = video.latest
                if frame is None:
                    if time.monotonic() - opened > ta.CAMERA_START_TIMEOUT:
                        break
                elif time.monotonic() - frame[0] > FRONT.stale_s:
                    break
                else:
                    latest[path] = frame
        finally:
            latest.pop(path, None)
            video.close()
        if not stop.is_set():
            print(f"Reconnecting {path}", flush=True)
            stop.wait(1)


def process(root, cfg, xyz, frames, front_frames=()):
    samples = []
    for i, (q, image, goal, stamp) in enumerate(frames, 1):
        path = root / f"pose-{i:02d}"
        path.mkdir()
        if i <= len(front_frames):
            front_stamp, front_image = front_frames[i - 1]
            arm.c.save_rgb(
                path / "front.png", cv.cvtColor(front_image, cv.COLOR_BGR2RGB)
            )
            arm.c.save_json(path / "front_time.json", {"skew_s": front_stamp - stamp})
        arm.c.save_rgb(path / "wrist.png", cv.cvtColor(image, cv.COLOR_BGR2RGB))
        arm.c.save_json(
            path / "state.json",
            {"q": q.tolist(), "target": goal.tolist(), "frame_time": stamp},
        )
        try:
            row, overlay = arm.match(image, q, xyz, cfg)
        except ValueError as exc:
            print(f"View {i} excluded. {exc}")
            continue
        row["view"] = i
        arm.c.save_rgb(path / "overlay.png", cv.cvtColor(overlay, cv.COLOR_BGR2RGB))
        arm.c.save_json(path / "sample.json", row)
        samples.append(row)
    return samples


class Controller(ta.Controller):
    def __init__(self, root, cfg, xyz):
        super().__init__(
            {"left_arm": ("", ""), SIDE: mac.RIGHT},
            {},
            submission=Path(__file__).resolve(),
            normalized=False,
        )
        self.camera_ports = PORTS.copy()
        self.root, self.cfg, self.xyz = root, cfg, xyz
        self.checked = None
        self.checked_at = -np.inf
        self.torque_limits = np.full(len(ta.JOINTS), LIMIT)
        self.rest_only = False
        self.folded_check = None
        self.folded_confirmed = False
        self.reset_goal = None
        self.started = self.complete = self.released = False
        self.stage = ""

    def camera_workers(self):
        return ta.CameraWorkers(self.frames, capture)

    def register(self, bus, name):
        values = self.gate.call(bus.sync_read, name, normalize=False, num_retry=0)
        return np.array([values[j] for j in ta.JOINTS])

    def health(self, bus, enabled):
        require(
            np.all(self.register(bus, "Torque_Enable") == int(enabled)),
            "Unexpected torque state",
        )
        require(
            np.all(self.register(bus, "Status") == 0), "Follower reported a motor fault"
        )
        v = self.register(bus, "Present_Voltage")
        t = self.register(bus, "Present_Temperature")
        ta.log_run(
            "scan_health",
            joints=list(ta.JOINTS),
            torque_enabled=enabled,
            voltage_tenths=v.tolist(),
            temperature_c=t.tolist(),
            outside_limits=[
                name
                for name, voltage, temp in zip(ta.JOINTS, v, t, strict=True)
                if not LIMITS.drive.healthy(voltage, temp)
            ],
        )

    def verify_hold(self, bus, q):
        self.health(bus, True)
        require(
            np.all(self.register(bus, "Torque_Limit") == self.torque_limits)
            and np.all(self.register(bus, "Goal_Velocity") == SPEED),
            "Reset drive limits changed",
        )
        saved = self.gate.call(
            bus.sync_read, "Goal_Position", normalize=True, num_retry=0
        )
        require(
            max(abs(np.array([saved[j] for j in ta.JOINTS]) - self.reset_goal))
            < START_CHECK.readback_native
            and max(abs(q - self.reset_goal)) < START_CHECK.hold_native,
            "Reset hold changed. Check support before release.",
        )

    def resting_check(self, robots, q):
        # A read-only check can succeed on the folded arm. It never sets
        # self.checked, which is the separate authorization for a scan.
        self.health(robots[SIDE].bus, False)
        mac.MacController.base_offset(robots[SIDE])
        started = time.monotonic()
        while True:
            self.gate.check()
            current = self.read_state(robots)[SIDE]
            require(
                max(abs(current - q)) <= START_CHECK.rest_native,
                "Arm moved during the resting check.",
            )
            frames = [self.frames.get(key) for key in (mac.FRONT, mac.DEVICE)]
            if all(
                frame is not None
                and frame[0] >= started + START_CHECK.rest_frame_delay_s
                for frame in frames
            ):
                break
            if time.monotonic() - started > ta.CAMERA_START_TIMEOUT:
                raise RuntimeError(
                    "Arm readback OK. Waiting for fresh camera frames failed. Check USB and iPhone previews."
                )
            self.gate.latched.wait(0.05)
        samples = self.camera_samples(TASK)
        self.health(robots[SIDE].bus, False)
        path = Path(tempfile.mkdtemp(prefix="rest-", dir=self.root))
        data = {"q": q.tolist(), "torque_enabled": False, "motion_authorized": False}
        for name, (_, bgr) in samples.items():
            arm.c.save_rgb(path / f"{name}.png", cv.cvtColor(bgr, cv.COLOR_BGR2RGB))
        folded = self.cfg.get("from_folded", False) and not self.rest_only
        try:
            if folded:
                unfold_plan(q, self.cfg)
            else:
                reset_plan(q, self.cfg)
        except RuntimeError as exc:
            data["reset_blocker"] = str(exc)
            next_step = (
                "Reset blocked at rest. Use mechanical support with power disconnected."
            )
        else:
            next_step = "Reset path checks passed. Use Reset, then Check readiness."
        if self.rest_only:
            next_step = "Read-only session."
        try:
            data["grid"] = arm.check_board(
                self.cfg["board_pixels"],
                cv.cvtColor(samples["front"][1], cv.COLOR_BGR2RGB),
                self.cfg["bar_mm"],
                resting=True, cfg=self.cfg,
            )
            if folded and "reset_blocker" not in data:
                self.folded_check = (q.copy(), time.monotonic())
                next_step = (
                    "Fold identified. Reset requires verified physical clearance."
                )
            row, overlay = arm.match(samples["wrist"][1], q, self.xyz, self.cfg)
            arm.c.save_rgb(path / "overlay.png", cv.cvtColor(overlay, cv.COLOR_BGR2RGB))
            data["observation"] = row
            error = arm.residual(row, self.cfg["manual_deg"], self.cfg)
            data["manual_rms_mm"] = float(np.sqrt(np.mean(np.sum(error**2, axis=1))))
            optics = f"Wrist RMS {data['manual_rms_mm']:.2f} mm."
        except (ValueError, cv.error) as exc:
            data["optical_issue"] = str(exc)
            optics = f"Grid unverified. {str(exc).splitlines()[0][:155]}"
        arm.c.save_json(path / "rest.json", data)
        print(
            "Read-only observation",
            path,
            data.get("reset_blocker", ""),
            data.get("optical_issue", ""),
            flush=True,
        )
        return f"Arm and cameras OK. {optics} {next_step} Run disabled."

    def preflight(self, robots, *, resetting=False):
        robot = robots[SIDE]
        mac.MacController.base_offset(robot)
        q = self.read_state(robots)[SIDE].astype(float)
        if self.reset_goal is None:
            self.health(robot.bus, False)
        else:
            self.verify_hold(robot.bus, q)
        samples = self.camera_samples(TASK)
        if resetting and self.cfg.get("from_folded"):
            prior, self.folded_check = self.folded_check, None
            confirmed, self.folded_confirmed = self.folded_confirmed, False
            require(
                prior is not None
                and time.monotonic() - prior[1] < START_CHECK.readiness_s
                and max(abs(q - prior[0])) < START_CHECK.preflight_native,
                "Use Check readiness with a stable folded arm and verified board first.",
            )
            require(confirmed, "Physical clearance confirmation missing.")
            arm.check_board(
                self.cfg["board_pixels"],
                cv.cvtColor(samples["front"][1], cv.COLOR_BGR2RGB),
                self.cfg["bar_mm"],
                resting=True, cfg=self.cfg,
            )
            targets, margin = unfold_plan(q, self.cfg)
        elif resetting:
            targets, margin = reset_plan(q, self.cfg)
        else:
            targets, margin = plan(q, self.cfg)
            if "position_start" in self.cfg:
                try:
                    row = verify_sighting(samples["wrist"][1], q, self.xyz, self.cfg)
                    require(
                        np.linalg.norm(
                            np.subtract(row["delta_mm"], self.cfg["position_residual"])
                        )
                        <= WRIST.residual_change_mm,
                        "Wrist measurement changed from the saved reference. Re-register.",
                    )
                    check_saved_front(self.cfg, samples["front"][1])
                except (ValueError, RuntimeError, cv.error) as exc:
                    folder = Path(
                        tempfile.mkdtemp(prefix="failed-check-", dir=self.root)
                    )
                    for key in ("front", "wrist"):
                        arm.c.save_rgb(
                            folder / f"{key}.png",
                            cv.cvtColor(samples[key][1], cv.COLOR_BGR2RGB),
                        )
                    arm.c.save_json(
                        folder / "check.json", {"q": q.tolist(), "error": str(exc)}
                    )
                    print("Failed camera check saved in", folder, flush=True)
                    raise
            else:
                arm.match(samples["wrist"][1], q, self.xyz, self.cfg)
        q2 = self.read_state(robots)[SIDE]
        require(
            max(abs(q2 - q)) <= START_CHECK.preflight_native,
            "Arm shifted during preflight",
        )
        self.action_values = {SIDE: ta.ActionValues(q, q)}
        return q, targets, margin

    def read_ta_limits(self, bus):
        # TA Lift leaves Torque_Limit (RAM) alone. Its gripper override
        # concerns a separate persistent register, Max_Torque_Limit.
        limits = self.register(bus, "Torque_Limit")
        maxima = self.register(bus, "Max_Torque_Limit")
        require(
            np.all((limits > 0) & (limits <= maxima) & (maxima <= 1000)),
            "Invalid follower torque limits.",
        )
        require(
            maxima[-1] == ta.GRIPPER_MAX_TORQUE,
            "Gripper maximum differs from TA configuration. No EEPROM changes made.",
        )
        ta.log_run(
            "scan_torque_limits", runtime=limits.tolist(), maximum=maxima.tolist()
        )
        return limits

    def check_deadline(self):
        require(
            time.monotonic() < getattr(self, "deadline", np.inf),
            f"{SCAN.diagnostic_s:g} s command limit reached. Torque may remain on.",
        )

    def engage(self, robots, q):
        robot = robots[SIDE]
        bus = robot.bus
        # Only transient RAM limits. Never raise an existing lower cap.
        settings = [("Goal_Velocity", SPEED)]
        if self.cfg.get("ta_torque"):
            require(
                np.array_equal(self.read_ta_limits(bus), self.torque_limits),
                "Torque limits changed. Repeat Check readiness.",
            )
        else:
            settings.insert(0, ("Torque_Limit", LIMIT))
        for reg, cap in settings:
            old = self.register(bus, reg)
            require(
                np.all(old >= cap)
                if reg == "Torque_Limit"
                else np.all((old == 0) | (old >= cap)),
                f"Unexpected {reg}",
            )
            self.gate.call(
                bus.sync_write, reg, dict.fromkeys(ta.JOINTS, cap), normalize=False
            )
            require(np.all(self.register(bus, reg) == cap), f"Cannot verify {reg}")
        require(np.all(self.register(bus, "Goal_Time") == 0), "Unexpected goal time")
        self.health(bus, False)
        self.camera_samples(TASK)
        require(
            max(abs(self.read_state(robots)[SIDE] - q)) <= START_CHECK.preflight_native,
            "Start shifted before enabling",
        )
        # Verify the initial broadcast before enabling any drive explicitly.
        self.check_deadline()
        self.send(robot, q)
        saved = self.gate.call(
            bus.sync_read, "Goal_Position", normalize=True, num_retry=0
        )
        require(
            max(abs(np.array([saved[j] for j in ta.JOINTS]) - q))
            < START_CHECK.readback_native,
            "Start target readback mismatch",
        )
        for joint in ta.JOINTS:
            self.check_deadline()
            self.gate.call(bus.enable_torque, joint)
        self.health(bus, True)
        start = time.monotonic()
        last = start
        while time.monotonic() - start < START_CHECK.engage_s:
            self.camera_samples(TASK)
            require(
                max(abs(self.read_state(robots)[SIDE] - q)) < START_CHECK.drift_native,
                "Startup drift",
            )
            require(time.monotonic() - last < SCAN.max_gap_s, "Slow startup feedback")
            last = time.monotonic()
            self.gate.latched.wait(START_CHECK.poll_s)

    def run_scan(self, robots, q, targets, *, resetting=False):
        robot = robots[SIDE]
        bus = robot.bus
        timed = self.cfg.get("five_seconds", False)
        require(
            not timed or ("position_start" in self.cfg and not resetting),
            "Timed scan requires saved position",
        )
        self.deadline = time.monotonic() + SCAN.diagnostic_s if timed else np.inf
        if self.reset_goal is None:
            self.engage(robots, q)
        else:
            self.verify_hold(bus, self.read_state(robots)[SIDE])
        unfolding = resetting and self.cfg.get("from_folded", False)
        sweep = (
            HomeTASweep(q, targets, self.cfg, time.monotonic())
            if self.cfg.get("ta_scan")
            else Sweep(
                q,
                targets,
                self.cfg,
                time.monotonic(),
                resetting=resetting,
                unfolding=unfolding,
            )
        )
        self.sweep = sweep
        health_at = 0
        while not sweep.done:
            tick = time.monotonic()
            self.gate.check()
            if tick >= health_at:
                self.health(bus, True)
                require(
                    np.all(self.register(bus, "Goal_Velocity") == SPEED),
                    "Speed setting changed",
                )
                require(
                    np.all(self.register(bus, "Torque_Limit") == self.torque_limits),
                    "Torque limit changed",
                )
                health_at = tick + SCAN.health_period_s
            measured = self.read_state(robots)[SIDE].astype(float)
            pair = self.camera_samples(TASK)
            stamp, frame = pair["wrist"]
            before = len(sweep.frames)
            target = sweep.advance(measured, stamp, frame, time.monotonic())
            if len(sweep.frames) > before:
                front_time, front_image = pair["front"]
                sweep.front_frames.append((front_time, front_image.copy()))
            self.stage = (
                f"Reset {min(sweep.index + 1, len(targets))}/{len(targets)}"
                if resetting
                else f"{len(sweep.frames)}/{view_count(self.cfg)} captured"
            )
            self.action_values = {SIDE: ta.ActionValues(target, target)}
            if timed:
                self.stage = f"Timed scan · {max(0, self.deadline - time.monotonic()):.1f} s remaining"
                if time.monotonic() >= self.deadline:
                    ta.log_run("timed_scan_limit", captures=len(sweep.frames))
                    return
            self.send_policy_target(SIDE, robot, target)
            rate = ta.RATE if self.cfg.get("ta_scan") else SCAN.rate_hz
            self.gate.latched.wait(max(0, 1 / rate - (time.monotonic() - tick)))
        self.gate.check()

    def execute_operation(self, operation, name):
        require(
            name == "lift"
            and not self.normalized
            and self.arms[SIDE] == mac.RIGHT
            and self.arms["left_arm"] == ("", "")
            and self.camera_ports == PORTS,
            "This scan requires the home_right Lift rig in degrees.",
        )
        require(
            not self.rest_only or operation == "check",
            "Read-only session. Motion disabled.",
        )
        require(
            operation != "home" or "position_start" not in self.cfg,
            "Reset disabled for saved positions.",
        )
        robots = {}
        try:
            if operation in ("check", "release"):
                self.folded_check = None
                self.folded_confirmed = False
            if operation == "release":
                self.checked = None
                self.release_torque(robots)
                require(
                    np.all(self.register(robots[SIDE].bus, "Torque_Enable") == 0),
                    "Cannot verify torque off",
                )
                self.released = True
                self.reset_goal = None
                return "Torque off verified. Disconnect motor power before clearing the board. Close to finish."
            require(
                operation in ("check", "run", "home") and not self.started,
                "Start a new calibration session.",
            )
            self.open_robots(TASK.homes, robots)
            prior, self.checked = self.checked, None
            if operation == "check" and self.reset_goal is None:
                rest = self.read_state(robots)[SIDE].astype(float)
                if self.rest_only or (
                    "position_start" not in self.cfg and np.any(abs(rest - START) > TOL)
                ):
                    return self.resting_check(robots, rest)
            if operation == "home":
                require(
                    self.reset_goal is None,
                    "Already holding the scan start. Use Check readiness.",
                )
                q, targets, margin = self.preflight(robots, resetting=True)
                arm.c.save_json(
                    self.root / "reset.json",
                    {
                        "start": q.tolist(),
                        "targets": targets.tolist(),
                        "clearance": margin,
                    },
                )
                self.started = True
                self.released = False
                try:
                    self.run_scan(robots, q, targets, resetting=True)
                    self.reset_goal = targets[-1].copy()
                    self.verify_hold(robots[SIDE].bus, self.read_state(robots)[SIDE])
                except ta.Stopped:
                    raise
                except Exception as exc:
                    raise RuntimeError(
                        f"Reset stopped. Torque may remain on. {exc}"
                    ) from exc
                finally:
                    self.stage = ""
                self.started = False
                return "Reset complete. Torque ON. Keep clear and use Check readiness before Run scan."
            q, targets, margin = self.preflight(robots)
            if operation == "check":
                if self.cfg.get("ta_torque"):
                    self.torque_limits = self.read_ta_limits(robots[SIDE].bus)
                    print(
                        "Keeping runtime torque limits", self.torque_limits, flush=True
                    )
                self.checked = q
                self.checked_at = time.monotonic()
                if self.cfg.get("ta_torque"):
                    return f"Check passed. Keeping raw torque limits {self.torque_limits.tolist()}. Verify mechanical catch."
                return "Check passed. Confirm clear path and mechanical catch before Run scan."
            require(
                prior is not None
                and max(abs(prior - q)) < START_CHECK.readiness_native
                and (
                    "position_start" not in self.cfg
                    or time.monotonic() - self.checked_at < START_CHECK.readiness_s
                ),
                "Repeat Check readiness.",
            )
            self.started = True
            self.released = False
            arm.c.save_json(
                self.root / "plan.json",
                {"start": q.tolist(), "targets": targets.tolist(), "clearance": margin},
            )
            try:
                self.run_scan(robots, q, targets)
            except ta.Stopped:
                raise
            except Exception as exc:
                raise RuntimeError(
                    f"Scan stopped. Torque may remain on. {exc}"
                ) from exc
            self.complete = True
            if self.cfg.get("five_seconds"):
                return "Timed scan ended. Torque remains on. Verify mechanical support before Release torque."
            return "Scan finished. Torque remains on. Verify mechanical support before Release torque."
        except Exception as exc:
            # The TA status line can wrap below the window on small displays.
            print(f"{operation} failed. {exc}", flush=True)
            raise
        finally:
            for robot in robots.values():
                robot.bus.disconnect(disable_torque=False)
            if (
                operation == "run"
                and hasattr(self, "sweep")
                and not self.sweep.resetting
            ):
                self.samples = process(
                    self.root,
                    self.cfg,
                    self.xyz,
                    self.sweep.frames,
                    self.sweep.front_frames,
                )
                self.stage = ""


class Console(ta.Console):
    def refresh(self):
        if self.controller.checked is None:
            self.ready = False
        super().refresh()
        for w in [
            self.policy_entry,
            self.policy_apply_button,
            self.units_toggle,
            *self.port_widgets,
            *self.selectors,
        ]:
            w.configure(state="disabled")
        self.buttons["run"].configure(
            text=f"Scan ≤{SCAN.diagnostic_s:g} s"
            if self.controller.cfg.get("five_seconds")
            else "Run scan"
        )
        if self.controller.cfg.get("from_folded"):
            self.buttons["home"].configure(text="Unfold + Reset")
            if self.controller.folded_check is None:
                self.buttons["home"].configure(state="disabled")
        if (
            "position_start" in self.controller.cfg
            or self.controller.started
            or self.controller.reset_goal is not None
        ):
            self.buttons["home"].configure(state="disabled")
        if self.controller.started:
            for k in ("check", "run"):
                self.buttons[k].configure(state="disabled")

        if self.controller.complete and not self.busy and not self.closing:
            if self.controller.released and self.controller.cfg.get("pipeline"):
                self.root.after_idle(self.close)
            elif not self.controller.released:
                self.prompt.set("Scan finished. Support the arm and select Release torque.")

    def select_task(self, _event=None):
        super().select_task(_event)
        self.prompt.set(
            f"Home checkerboard · {view_count(self.controller.cfg)} views · keep clear · Esc stops new commands"
        )
        if not self.controller.gate.latched.is_set():
            self.status.set(
                "Check readiness can inspect a folded arm without motion. Reset requires a supported pose."
            )

        if self.controller.cfg.get("pipeline") and not self.controller.gate.latched.is_set():
            self.status.set("Position references accepted. Select Check readiness, then Run scan.")

        if (
            self.controller.cfg.get("from_folded")
            and not self.controller.gate.latched.is_set()
        ):
            self.status.set(
                "Use Check readiness in the measured folded pose. Unfold + Reset is a powered operation."
            )

    def stop(self):
        self.controller.folded_check = None
        self.controller.folded_confirmed = False
        super().stop()

    def show_actions(self):
        super().show_actions()
        if not self.controller.action_values:
            for j, value in zip(
                ta.JOINTS, start_window(self.controller.cfg)[0], strict=True
            ):
                self.action_table.set(f"{SIDE}:{j}", "target", f"{value:.1f}")
            self.units_label.configure(
                text="Supported scan start in degrees · jaw in %"
            )
        if (
            self.busy
            and self.controller.stage
            and not self.controller.gate.latched.is_set()
        ):
            self.status.set(
                f"Calibration · {self.controller.stage} · Stay clear. Esc stops new commands. Torque may stay on."
            )

    def start(self, operation):
        from tkinter import messagebox

        if operation in ("home", "run", "release"):
            action = "Reset to scan start" if operation == "home" else "Run scan"
            question = (
                f"{action} will move the arm. Confirm elbow tracking has been verified, an independent mechanical catch protects the full path, everyone is clear and the cutoff is accessible. Proceed?"
                if operation in ("home", "run")
                else "The arm can drop. Is it already mechanically supported with everyone clear?"
            )
            if operation == "run" and "position_start" in self.controller.cfg:
                question = (
                    "Confirm the sheet, iPhone and base have stayed fixed since registration. The arm may obscure the front view. "
                    + question
                )
            if operation == "run" and self.controller.cfg.get("ta_torque"):
                question = (
                    f"TA mode keeps raw torque limits {self.controller.torque_limits.tolist()} "
                    f"in joint order. These may exceed the local cap of {LIMIT}. "
                    + question
                )
            if operation == "run" and self.controller.cfg.get("five_seconds"):
                question = (
                    f"Up to {SCAN.diagnostic_s:g} seconds of commands including engagement. No automatic return or torque release. "
                    + question
                )
            if operation == "home" and self.controller.cfg.get("from_folded"):
                question = (
                    "The models predict possible self-contact and table contact at rest. "
                    "Proceed only if both jaws were measured at least 10 mm above the sheet, "
                    "the folded links, wrist and gripper are free of contact, and cables are clear. "
                    "The elbow moves first, then the shoulder. " + question
                )
            if not messagebox.askyesno(
                "Home calibration", question, default="no", parent=self.root
            ):
                return
        if operation == "home" and self.controller.cfg.get("from_folded"):
            self.controller.folded_confirmed = True
        super().start(operation)
        if self.busy and operation in ("run", "home"):
            self.status.set(
                "Checking scan start. Stay clear. Esc stops new commands. Torque may remain on."
            )


def rest_session(root):
    """Reuse only the board selected in this TA session, with live visual verification."""
    cfg = arm.read(root / "settings.json")
    f = arm.front_camera(cfg)
    for path in root.glob("board-*/home_calibration.json"):
        board = arm.read(path)
        xy = arm.c.checker_world(board["checker_fit"])
        xyz = np.c_[xy, np.zeros(len(xy))] - arm.front.HOME_ORIGIN
        uv = cv.projectPoints(
            (xyz - board["camera_center_mm"])
            @ np.array(board["world_to_cv_rotation"]).T,
            np.zeros(3),
            np.zeros(3),
            f.K,
            f.D,
        )[0][:, 0]
        if np.allclose(uv, cfg["board_pixels"], atol=0.01):
            ctrl = Controller(root, cfg, xyz)
            ctrl.rest_only = True
            return ctrl
    raise ValueError(
        "No matching board registration. Use the original TA calibration session folder."
    )


def rest_check(root):
    controller = rest_session(root)
    with mac.session_log():
        return ta.run_headless(controller, "check", "lift")


def launch(
    bar,
    *,
    from_folded=False,
    from_position=None,
    five_seconds=False,
    ta_torque=False,
    ta_scan=False,
    pipeline=False,
):
    require(
        not ta_scan or (from_position and not (from_folded or five_seconds)),
        "TA scan requires a saved home start and full scan mode",
    )
    require(
        not five_seconds or (from_position and not from_folded),
        "Timed scan requires saved position",
    )
    if ta.GUI_IMPORT_ERROR:
        raise RuntimeError(ta.GUI_IMPORT_ERROR)
    cfg = arm.settings()
    parent = Path("runs/home-arm")
    parent.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="ta-", dir=parent)).resolve()
    print("Session", root)
    snapshot(root)
    if not ta_scan:
        for warning in warnings_for(LIMITS):
            print("Limits warning:", warning)
    if from_position:
        cfg, xyz, uv = position_session(from_position, bar)
        cfg["ta_scan"] = ta_scan
        cfg["pipeline"] = pipeline
        plan(np.array(cfg["position_start"]), cfg)
        cfg["five_seconds"] = five_seconds
        cfg["ta_torque"] = ta_torque
        arm.remember_position(from_position)
        print(
            "Saved start. Reset disabled. Check readiness reads only. Stop can leave torque on."
        )
    else:
        print(
            "Prepare the board with motor power disconnected. Keep the arm supported clear of the tape."
        )
        xyz, uv = arm.board_capture(root, bar, partial=from_folded)
        cfg.update(board_pixels=uv.tolist(), bar_mm=bar, from_folded=from_folded)
        print(
            "Reset moves to the calibration start. Check readiness reads only. Stop can leave torque on."
        )
    arm.c.save_json(root / "settings.json", cfg)
    print(
        "Supported start in console degrees, jaw percent and tolerance",
        *start_window(cfg),
    )
    controller = Controller(root, cfg, xyz)
    with mac.session_log():
        window = ta.tk.Tk()
        ui = Console(window, controller)
        try:
            window.mainloop()
        finally:
            controller.gate.latched.set()
            workers = list(ui.cameras.workers.values())
            ui.cameras.close()
            # LocalVideo.close may take longer than the console's 0.5 s join.
            for _, _, worker in workers:
                worker.join(timeout=5)
    if not controller.started and controller.reset_goal is None:
        print("Console closed without a scan. Rest checks are saved under", root)
        return
    if not controller.complete or not controller.released:
        raise RuntimeError(
            "Scan incomplete or release unverified. Torque may remain on. Keep clear."
        )
    if five_seconds:
        print("Timed diagnostic only. No calibration fit.", root)
        return
    finish_calibration(controller, root, cfg, uv, bar, ta_scan, pipeline)


def finish_calibration(controller, root, cfg, uv, bar, ta_scan, pipeline):
    from tkinter import messagebox

    dialog = ta.tk.Tk()
    dialog.withdraw()
    try:
        while messagebox.askokcancel(
            "Final board photo",
            "Torque release verified. Disconnect motor power and clear the whole board "
            "without moving the sheet or iPhone. Select OK to take the final photo.",
            parent=dialog,
        ):
            try:
                image = arm.front.capture(arm.front.Front("home", "lift"), mac.FRONT)
                arm.check_board(uv, image, bar, cfg=cfg)
                arm.c.save_rgb(root / "final.png", image)
                break
            except (OSError, ValueError, subprocess.TimeoutExpired, cv.error) as exc:
                messagebox.showerror("Board photo failed", str(exc), parent=dialog)
        else:
            return
        result = arm.report(controller.samples, cfg)
        arm.c.save_json(root / "comparison.json", result)
        if ta_scan and len(controller.samples) >= arm.c.TA_SCAN.min_views:
            from .home_joint_study import study

            study(root)
        arm.validated_angles(result)
        manual, fitted = result["mean_pose_rms_mm"]
        summary = f"Held-out error: {manual:.2f} mm → {fitted:.2f} mm."
        if pipeline:
            arm.select_fit(root)
            summary += " Selected for home MT-06 Lift runs."
        print(summary, root, flush=True)
        messagebox.showinfo("Calibration complete", f"{summary}\n{root}", parent=dialog)
    except (OSError, ValueError, RuntimeError, cv.error) as exc:
        messagebox.showerror("Calibration incomplete", f"{exc}\n{root}", parent=dialog)
        raise
    finally:
        dialog.destroy()


def simulate(bar, *, from_folded=False, from_position=None, ta_scan=False):
    require(not ta_scan or from_position, "TA scan requires a saved home start")
    if from_position:
        cfg, xyz, _ = position_session(from_position, bar)
        cfg["ta_scan"] = ta_scan
        print("Offline rehearsal only. No devices. No Reset.")
        return simulate_scan(np.array(cfg["position_start"]), cfg, xyz)
    cfg = arm.settings()
    q = FOLDED.copy() if from_folded else np.array([-4.0, -86.0, 82.0, 63.0, 0.0, 22.6])
    print("Offline rehearsal only. No devices. Example supported Reset pose", q)
    reset_targets, reset_margin = (unfold_plan if from_folded else reset_plan)(q, cfg)
    reset = Sweep(q, reset_targets, cfg, 0.0, resetting=True, unfolding=from_folded)
    elapsed = 0.0
    while not reset.done:
        elapsed += 1 / SCAN.rate_hz
        q = reset.advance(q, elapsed - 0.05, None, elapsed)
    require(
        np.all(abs(q - START) <= TOL) and not reset.frames, "Reset rehearsal failed"
    )
    print(
        f"Reset took {elapsed:.1f} s with ideal tracking. Modeled jaw clearance in mm",
        reset_margin,
    )
    xyz = np.c_[
        arm.c.checker_xy(arm.c.checker_pitch(bar), "right") - [0, 119], np.zeros(54)
    ]
    simulate_scan(q, cfg, xyz)


def simulate_scan(q, cfg, xyz):
    scan_start = q.copy()
    targets, margin = plan(q, cfg)
    print("Scan start", q)
    print("Modeled jaw clearance in mm", margin)
    sweep = (HomeTASweep if cfg.get("ta_scan") else Sweep)(q, targets, cfg, 0.0)
    now = 0.0
    k = np.array(cfg["lens"]["K"])
    minimum = 54
    while not sweep.done:
        now += 1 / (ta.RATE if cfg.get("ta_scan") else SCAN.rate_hz)
        q = sweep.advance(q, now - 0.05, np.zeros((1, 1)), now)
    for i, (angles, _, _, _) in enumerate(sweep.frames, 1):
        uv = arm.geo.project(arm.camera(angles, cfg["manual_deg"], cfg), xyz, k, None)
        count = int(
            ((uv > [10, 10]) & (uv < [630, WRIST.clear_height_px])).all(axis=1).sum()
        )
        print(
            f"View {i:02}  {angles[:5].round(1)}  {count} predicted corners above the fingers"
        )
        minimum = min(minimum, count)
    require(
        minimum >= WRIST.min_corners
        and np.allclose(q, scan_start)
        and len(sweep.frames) == view_count(cfg),
        "Invalid optical path or end pose",
    )
    print(
        f"{len(sweep.frames)} captures, {now:.1f} s with ideal tracking. No load or obstacle model."
    )
