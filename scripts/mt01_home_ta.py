"""Use the Track 1 console with Mac cameras and the fitted home_right Lift policy."""

import argparse
import json
import logging
import tempfile
import time
import weakref
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import cv2 as cv
import numpy as np

from scripts.align_iphone import LocalVideo, shelf_calibration
from scripts.check_home_lift import DEVICE, LENS, D, front_map, home_correction, rectify
from scripts.home_console import ta
from scripts.mt01_action_chunks import LiftChunks
from scripts.mt06_grasp_lift import GraspAndLift, GraspStop, HoldComplete
from scripts.phone_reseat import ShelfTape, remap_front
from so101.config import compose_run

ROOT = Path(__file__).resolve().parents[1]

FRONT = "iPhone Camera"
RIGHT = ("/dev/cu.usbmodem5B901009721", "home_right")
POLICY = ROOT / "scripts/mt01_course_policy.py"
MT06_POLICY = ROOT / "scripts/mt06_course_policy.py"
# Settled course pose in policy coordinates, with 1.5° less wrist flex to
# clear the shoulder. The nominal pre-settling pose intersects the table.
# See experiments/mt01-sim-gap.md. Last component is jaw travel in percent.
HOME_LIFT_START = (8.72, -92.23, 85.21, 67.30, 7.87, 22.37)


def return_waypoints(start, goal):
    """Keep the elbow from folding ahead of the shoulder on an extended return."""
    shoulder_travel = start[1] - goal[1]
    if shoulder_travel <= 15 or goal[2] - start[2] <= 10:
        return
    # Subdivide the return into ~10° sections. Raise the shoulder up to
    # 12° ahead of the straight interpolation, tapering at both endpoints.
    sections = int(np.ceil(np.max(np.abs(goal - start)) / 10))
    for i in range(1, sections):
        t = i / sections
        point = start + t * (goal - start)
        point[1] = max(goal[1], point[1] - 12 * 4 * t * (1 - t))
        yield point


def pipeline_front_calibration(path):
    """Express the fitted iPhone pose in the convention used by the home image warp."""
    from console.mt06_b import home_arm, roll_fit

    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"]))
            pose = np.asarray(meta["front_pose"])
        camera = home_arm.front.Front("home", "lift")
        rotation = home_arm.c.rotation(pose)
        center = pose[:3] - home_arm.front.HOME_ORIGIN
        intrinsics, distortion = meta.get("front_K", camera.K), meta.get("front_D", camera.D)
    else:
        folder = path.parent
        cfg = home_arm.read(folder / "settings.json")
        board = roll_fit.home_camera(folder, cfg)
        rotation = np.asarray(board["world_to_cv_rotation"])
        center = np.asarray(board["camera_center_mm"])
        intrinsics, distortion = board["raw_K"], board["distortion"]
    transform = np.eye(4)
    transform[:3, :3] = rotation.T @ np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
    transform[:3, 3] = center / 1000
    return dict(profile=str(path.resolve()), size=[1280, 720], raw_K=intrinsics,
                raw_distortion_k1_k2_p1_p2_k3=distortion, camera_to_table_sapien_m=transform)


def calibrated_front_map(cal):
    from console.mt06_b.home_arm import single_front_points
    from scripts.align_iphone import project

    pixels = np.indices((480, 640)).reshape(2, -1)[::-1].T
    return project(single_front_points(pixels), cal).reshape(480, 640, 2).astype(np.float32)


def capture(path, _pixel_format, latest, stop, *, single_thread_output=False, require_registration=False, front_cal=None):
    """Supply the TA camera worker with (original receipt time, 640x480 BGR)."""
    if path == FRONT:
        cal = front_cal or shelf_calibration()
        if front_cal is None:
            grid = front_map(compose_run("lift_env").setup, calibration=cal)
        else:
            grid = calibrated_front_map(cal)
        size = (1280, 720, "nv12")
    elif path == DEVICE:
        lens = json.loads(LENS.read_text())
        size = (640, 480, "uyvy422")
    else:
        return  # No left wrist on this rig.

    while not stop.is_set():
        stream = LocalVideo(path, *size, single_thread_output=single_thread_output)
        try:
            previous = None
            if path == FRONT:
                registration = ShelfTape(cal)
                active_grid = grid
                zoom = 1.0
                first = None
                next_notice = None
            while not stop.wait(0.005) and stream.process.poll() is None:
                sample = stream.latest
                if sample is None or sample[0] == previous:
                    continue
                stamp, frame = sample
                if path == FRONT:
                    # Measure once per connection, before the arm can obscure
                    # the tape. Do not chase the gripper during a rollout.
                    if registration is not None:
                        if first is None:
                            first = stamp
                        registration.update(frame, stamp)
                        if require_registration and not registration.valid:
                            # Do not publish even a provisional front frame to this mode.
                            if next_notice is None or stamp >= next_notice:
                                print("Waiting for front tape registration.", registration.reason, flush=True)
                                next_notice = stamp + 3
                            previous = stamp
                            continue
                        if registration.since is not None and registration.zoom != zoom:
                            zoom = registration.zoom
                            active_grid = registration.adjusted(grid)
                        if registration.valid or stamp - first >= 2.0:
                            if not registration.valid:
                                print("iPhone tape alignment unverified. Check the phone position.", flush=True)
                            ta.log_run(
                                "front_projection", profile=cal["profile"], size=cal["size"],
                                verified=registration.valid, zoom=zoom, strip_offsets_mm=registration.offsets,
                                destination="ta_single" if front_cal is not None else "nominal",
                            )
                            registration = None
                    frame = remap_front(frame, active_grid)
                else:
                    frame = rectify(frame, lens)
                latest[path] = (stamp, frame)
                previous = stamp
        finally:
            latest.pop(path, None)
            stream.close()
        stop.wait(1)


def red_region(rgb):
    """Describe the largest red patch in a policy image, without retaining pixels."""
    # Same red contrast criterion as align_iphone.cube_check. Reflections
    # and other red objects are possible, especially with a hidden cube.
    r, g, b = cv.split(rgb.astype(np.int16))
    mask = (r > 65) & (r - np.maximum(g, b) > np.maximum(35, r * .34))
    count, _, stats, centers = cv.connectedComponentsWithStats(mask.astype(np.uint8))
    if count <= 1:
        return None
    i = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])
    return {
        "xy": ((centers[i] + .5) / rgb.shape[1::-1]).tolist(),
        "pixels": int(stats[i, cv.CC_STAT_AREA]),
    }


def trace_grip_plans(policy):
    """Observe the Mac session's MT-01 forward passes before action selection."""
    reference = weakref.ref(policy)

    def observe(_model, inputs, outputs):
        current = reference()
        if current is None:
            return
        # PyTorch forward hooks must return None to preserve the original outputs.
        # The auxiliary red locations are normalized predictions, not detections.
        prediction, locations, _ = outputs
        front, wrist = inputs[0][0, -1].numpy()
        ta.log_run(
            "mt01_grip_plan",
            first_step=current.step + 1,
            stride=current.stride,
            close_logits=prediction[0, :, 0, 5].tolist(),
            red_xy_front=locations[0, 0, 0].tolist(),
            red_xy_wrist=locations[0, 1, 0].tolist(),
            red_region_front=red_region(front),
            red_region_wrist=red_region(wrist),
        )

    return policy.model.register_forward_hook(observe)


def trace_ensemble_plan(step, member, rgb, chunk):
    """The released MT-06 selector returns five commands per decision."""
    ta.log_run(
        "mt06_grip_plan", first_step=step + 1, stride=len(chunk), member=member,
        close_logits=chunk[:, 5].tolist(),
        red_region_front=red_region(rgb[0]), red_region_wrist=red_region(rgb[1]),
    )


class FittedLift:
    """Keep MT-01's history, decoder and slew limits in the fitted frame."""

    def __init__(self, policy, offset):
        self.policy = policy
        self.offset = offset

    def get_action(self, observation):
        state = observation["state"]
        fitted = state["right_arm"] + self.offset
        inputs = {**observation, "state": {**state, "right_arm": fitted, "arm": fitted}}
        # Convert every decoded target back before the TA adapter logs and limits it.
        return self.policy.get_action(inputs) - self.offset


class MacController(ta.Controller):
    """Translate the home Lift reference without changing the course task table."""

    def camera_workers(self):
        return ta.CameraWorkers(self.frames, capture)

    def fitted_lift(self, policy, offset):
        return FittedLift(policy, offset)

    def uses_home_lift(self, task):
        return (
            task is ta.TASKS["lift"] and self.simulation is None
            and self.submission in (POLICY, MT06_POLICY) and self.arms["right_arm"][1] == RIGHT[1]
        )

    @staticmethod
    def base_offset(robot=None):
        profile = json.loads((D / "installed-home-right.json").read_text())
        if robot is not None and any(
            getattr(robot.calibration[joint], field) != value
            for joint, entry in profile.items()
            for field, value in entry.items()
        ):
            raise ValueError("The home_right calibration differs from the fitted Lift profile.")
        return home_correction(profile)

    def lift_offset(self, base):
        return base

    def reset_task(self, task, base):
        target = np.subtract(HOME_LIFT_START, self.lift_offset(base))
        return ta.Task(task.prompt, {"right_arm": tuple(target.tolist())})

    def home(self, task, robots):
        if not self.uses_home_lift(task):
            return super().home(task, robots)
        base = self.base_offset(robots["right_arm"])
        fitted = self.reset_task(task, base)
        target = np.asarray(fitted.homes["right_arm"])
        ta.log_run("mt01_reset_target", console=target.tolist(), policy=HOME_LIFT_START)
        state = self.read_state(robots)
        self.enable_hold(robots, state)
        if ta.pose_mismatches(state, fitted.homes, ta.ALL_JOINTS, ta.RESET_TOLERANCE):
            # Use the TA motion loop for every stage, including its step limits,
            # stop gate, feedback and stall detection. The gripper stays open
            # while the arm folds. The course and lab tasks remain untouched.
            arm = slice(None, -1)
            self.move_to_reset_targets(
                robots, {"right_arm": np.array([ta.RESET_GRIPPER_OPEN])}, slice(-1, None), "opening the gripper"
            )
            start = self.read_state(robots)["right_arm"][arm]
            for point in return_waypoints(start, target[arm]):
                self.move_to_reset_targets(
                    robots, {"right_arm": point}, arm, "returning above the table",
                    stall_tolerance=ta.HOME_TOLERANCE[arm],
                )
            self.move_to_reset_targets(
                robots, {"right_arm": target[arm]}, arm, "returning the arm",
                stall_tolerance=ta.HOME_TOLERANCE[arm],
            )
            self.move_to_reset_targets(
                robots, fitted.homes, ta.ALL_JOINTS, "settling into the starting pose",
                stall_tolerance=ta.HOME_TOLERANCE,
            )
        actual = self.read_state(robots)["right_arm"]
        error = actual - target
        ta.log_run("mt01_reset_result", console=actual.tolist(),
                   policy=(HOME_LIFT_START + error).tolist(), error=error.tolist())

    def observation(self, name, task, robots, *, require_home=False):
        fitted = require_home and not self.normalized and self.uses_home_lift(task)
        if fitted:
            offset = self.base_offset(robots["right_arm"])
            task = self.reset_task(task, offset)
        obs = super().observation(name, task, robots, require_home=require_home)
        # The TA console resets the policy before the first observation of each
        # Check and Run. Only that observation has require_home set.
        if fitted and not isinstance(self.policy.policy, FittedLift):
            # Each Check or Run owns a fresh model. No hooks on the lab policy
            # or simulation replays, and no camera frames in the session log.
            self.policy.policy = self.fitted_lift(self.policy.policy, offset)
            if ta.RUN_LOG.handlers:
                if self.submission == MT06_POLICY:
                    self.policy.policy.policy.on_plan = trace_ensemble_plan
                elif self.submission == POLICY:
                    trace_grip_plans(self.policy.policy.policy)
            offset = self.policy.policy.offset
            ta.log_run("policy_angle_offset", calibration_id=RIGHT[1], degrees=offset[:5].tolist())
            print("Lift · home_right fitted angles (degrees)", offset[:5].round(3), flush=True)
        return obs


def home_fit_angles(path):
    """Use only the home arm fit here. This controller already projects both camera feeds."""
    from console.mt06_b.home_arm import validated_angles

    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            meta = json.loads(str(archive["metadata"]))
        if meta.get("setup") != "home" or meta.get("version") != 3:
            raise ValueError("Expected a right-only home station")
        return validated_angles(meta["comparison"])
    return validated_angles(json.loads(path.read_text()))


class CorrectedLift(FittedLift):
    """Use the home table frame for angles and align wrist pixels for the policy."""

    def __init__(self, policy, offset, *, chunk_21=False, ensemble=False, home_angles=None):
        from scripts.mt01_lift_timing import RollingVision
        from scripts.mt01_wrist_projection import FIT, aligned_offset, wrist_grid

        fit = json.loads(FIT.read_text())
        if chunk_21:
            if policy.stride != 5:
                raise ValueError("The 21-action experiment requires MT-01's five-command history spacing")
            policy = LiftChunks(policy, 21)
        super().__init__(policy, aligned_offset(offset, fit))
        self.pan_delta_deg = fit["home_pan_delta_deg"]
        if home_angles is not None:
            # The fitted home pan already includes the table yaw correction.
            self.offset[:4] = home_angles
            self.pan_delta_deg = float(self.offset[0] - offset[0])
        self.plane_mm = fit["home_plane_mm"]
        fit["projection_plane_z_mm"] = -self.plane_mm
        lens = json.loads(LENS.read_text())
        if ensemble:
            from scripts.mt06_wrist import training_view
            self.grid = wrist_grid(lens, fit, target_view=training_view(lens))
        else:
            self.grid = wrist_grid(lens, fit)
        # A fresh adapter is created for each Check and Run. Keep hooks on the
        # original model, including its 30-step plan logger.
        # The three MT-06 backbones have independent weights. Its selector
        # encodes the complete RGB history with the newly drawn member.
        if not chunk_21 and not ensemble:
            policy.model.base = RollingVision(policy.model.base).eval()

    def get_action(self, observation):
        from scripts.mt01_wrist_projection import remap_wrist

        if isinstance(self.policy, LiftChunks):
            use_frame = self.policy.needs_frame()
        else:
            use_frame = self.policy.step % self.policy.stride == 0
        if use_frame:
            images = observation["images"]
            wrist = remap_wrist(images["wrist"], self.grid)
            observation = {**observation, "images": {**images, "wrist": wrist}}
        return super().get_action(observation)


class CorrectedMacController(MacController):
    """Keep the TA controller's wait between every send and the next observation."""

    _lift_sends = None
    chunk_21 = False
    finish_close = False
    grasp_and_lift = False
    home_angles = None
    front_cal = None
    recording_log = None
    recording = None

    def camera_workers(self):
        worker = partial(capture, single_thread_output=True)
        if self.front_cal is not None or self.grasp_and_lift:
            worker = partial(worker, front_cal=self.front_cal, require_registration=True)
        return ta.CameraWorkers(self.frames, worker)

    def lift_offset(self, base):
        from scripts.mt01_wrist_projection import FIT, aligned_offset

        return aligned_offset(base, json.loads(FIT.read_text()))

    def fitted_lift(self, policy, offset):
        if self.camera_ports.get("right_wrist") != DEVICE or self.camera_ports.get("front") != FRONT:
            raise ValueError("The home projection requires the home USB wrist and shelf iPhone")
        ensemble = self.submission == MT06_POLICY
        fitted = CorrectedLift(policy, offset, chunk_21=self.chunk_21, ensemble=ensemble,
                               home_angles=self.home_angles)
        if ensemble:
            from scripts.mt06_course_policy import REVISION, ROUND
            policy.finish_close = self.finish_close
            if self.grasp_and_lift:
                if ROUND != "30":
                    raise ValueError("Grasp and lift requires MT-06 round 30.")
                policy.grasp_lift = GraspAndLift(report=self.report_grasp)
            ta.log_run("mt06_ensemble", episode_seed=policy.episode_seed, switch_seed=policy.model.seed,
                       wrist_view="mt06_left", revision=REVISION, round=int(ROUND),
                       finish_close=self.finish_close, grasp_and_lift=self.grasp_and_lift)
        ta.log_run("mt06_home_correction" if ensemble else "mt01_home_correction",
                   wrist_plane_mm=fitted.plane_mm, pan_delta_deg=fitted.pan_delta_deg,
                   video_output_threads=1, reuse_image_features=not (ensemble or self.chunk_21), max_hz=ta.RATE,
                   stride=fitted.policy.stride, history_spacing=policy.stride,
                   timing="ta_post_send_wait", wait_ms=1000 / ta.RATE)
        return fitted

    def send_policy_target(self, side, robot, target):
        super().send_policy_target(side, robot, target)
        if self.submission == MT06_POLICY and isinstance(self.policy.policy, CorrectedLift):
            # Keep the next slew and jaw calculations in sync with the follower's
            # accepted command when the console or driver limits a target.
            fitted = self.policy.policy
            fitted.policy.previous = (self.action_values[side].sent + fitted.offset).astype(np.float32)
        if self._lift_sends is not None:
            self._lift_sends.append(time.monotonic())

    def action(self, observation, count):
        stamp = time.monotonic() if self.recording is not None else None
        targets = super().action(observation, count)
        if self.recording is not None:
            self.recording.submit(stamp, self.policy.policy.policy.step, observation["images"])
        return targets

    def run_lift(self, robots, task):
        if not isinstance(self.policy.policy, CorrectedLift):
            return super().run_lift(robots, task)
        # Record times passively. Starting a replan immediately after command
        # five sampled the old pose even when sends were correctly spaced.
        if self.recording_log is not None:
            from scripts.home_lift_video import LiftVideo

            self.recording = LiftVideo(self.recording_log, self.policy.policy.grid)
            ta.log_run("video_started", path=str(self.recording.path))
            print("Recording Lift to", self.recording.path, flush=True)
        self._lift_sends = sent = []
        try:
            return super().run_lift(robots, task)
        finally:
            self._lift_sends = None
            if self.recording is not None:
                video, self.recording = self.recording, None
                video.close()
                ta.log_run("video_finished", path=str(video.path), frames=video.frames, dropped=video.dropped)
            if len(sent) >= 2:
                hz = (len(sent) - 1) / (sent[-1] - sent[0])
                shortest = min(b - a for a, b in zip(sent, sent[1:]))
                event = "mt06_lift_timing" if self.submission == MT06_POLICY else "mt01_lift_timing"
                ta.log_run(event, commands=len(sent), hz=round(hz, 3),
                           min_interval_ms=round(shortest * 1000, 3))
                print(f"Lift · {len(sent)} commands · {hz:.2f} Hz", flush=True)


class GraspLiftController(CorrectedMacController):
    """Restrict the experimental handoff to the fitted home Lift setup."""

    grasp_and_lift = True
    grasp_phase = None
    gripping_tight = False

    def execute_operation(self, operation, name):
        if operation not in ("check", "run"):
            return super().execute_operation(operation, name)
        if (name != "lift" or self.submission != MT06_POLICY or self.normalized
                or self.arms["right_arm"] != RIGHT or self.finish_close or self.chunk_21):
            raise ValueError("Grasp and lift requires the home_right MT-06 Lift setup in degrees.")
        self.grasp_phase = "approach" if operation == "run" else None
        self.gripping_tight = False
        try:
            return super().execute_operation(operation, name)
        except HoldComplete:
            self.gate.check()
            return "Arm hold complete. Verify cube height visually. Torque remains on."
        finally:
            self.grasp_phase = None
            self.gripping_tight = False

    def report_grasp(self, **event):
        self.gripping_tight = event["gripping_tight"]
        self.grasp_phase = event["phase"]
        ta.log_run("mt06_grasp_phase", **event)
        print(f"Grasp and lift · {self.grasp_phase} · estimated tight grip {self.gripping_tight}"
              f" · command {event['step']} · close source {event.get('close_source', 'unknown')}", flush=True)

    def action(self, observation, count):
        targets = super().action(observation, count)
        values = self.action_values["right_arm"]
        if not np.array_equal(values.raw, values.limited):
            raise GraspStop("Grasp target would be clipped in console units.")
        return targets

    def camera_samples(self, task):
        samples = super().camera_samples(task)
        now = time.monotonic()
        if any(not 0 <= now - stamp <= .16 for stamp, _ in samples.values()):
            raise GraspStop("Grasp and lift needs both camera frames within 160 ms.")
        return samples


class MacConsole(ta.Console):
    def show_actions(self):
        phase = getattr(self.controller, "grasp_phase", None)
        if phase and self.busy and not self.controller.gate.latched.is_set():
            tight = "yes" if self.controller.gripping_tight else "no"
            self.status.set(f"Grasp and lift · {phase} · Tight grip estimated? {tight} · "
                            "Esc stops new commands. Torque may stay on.")
        values = self.controller.action_values
        if values is self.displayed_actions:
            return
        super().show_actions()
        task = ta.TASKS[self.task.get()]
        if not values and self.controller.uses_home_lift(task):
            fitted = self.controller.reset_task(task, self.controller.base_offset())
            for name, value in zip(ta.JOINTS, fitted.homes["right_arm"], strict=True):
                self.action_table.set(f"right_arm:{name}", "target", f"{value:.1f}")


@contextmanager
def session_log():
    logs = ROOT / "runs/console-v2"
    logs.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix="home-ta-", suffix=".jsonl", dir=logs, delete=False
    ) as stream:
        print(f"TA console log: {stream.name}", flush=True)
        handler = logging.StreamHandler(stream)
        ta.RUN_LOG.setLevel(logging.INFO)
        ta.RUN_LOG.propagate = False
        ta.RUN_LOG.addHandler(handler)
        try:
            yield Path(stream.name)
        finally:
            ta.RUN_LOG.removeHandler(handler)
            handler.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Run the TA Lift readiness check and exit")
    mode.add_argument("--run", action="store_true", help="Open the live TA GUI without starting motion")
    parser.add_argument("--corrected", action="store_true",
                        help="Experimental home Lift pan and wrist alignment, cached vision and TA timing")
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--chunk-21", action="store_true",
                         help="Use 21 actions per plan with five-command history for corrected home Lift")
    variant.add_argument("--mt06", action="store_true", help="Use the MT-06 five-step ensemble")
    parser.add_argument("--save", action="store_true", help="Record each home MT-06 Lift run as an MP4 beside the session log")
    parser.add_argument("--until-stopped", action="store_true", help="Run supervised home MT-06 Lift without an episode timer")
    parser.add_argument("--home-fit", type=Path, help="Passing home_right comparison.json or home station NPZ for MT-06 Lift")
    assist = parser.add_mutually_exclusive_group()
    assist.add_argument("--finish-close", action="store_true",
                        help="Experimental Lift only. Complete the jaw target ramp to 17 percent.")
    assist.add_argument("--grasp-and-lift", action="store_true",
                        help="MT-06 round 30 only. Check grasp feedback, raise vertically and hold.")
    args = parser.parse_args()
    if args.save and not (args.mt06 and args.run):
        parser.error("--save requires --run --corrected --mt06")
    if args.until_stopped and not (args.mt06 and args.run):
        parser.error("--until-stopped requires --run --corrected --mt06")
    if args.grasp_and_lift and not args.mt06:
        parser.error("--grasp-and-lift requires --mt06")
    if args.finish_close and not args.mt06:
        parser.error("--finish-close requires --mt06")
    if args.chunk_21 and not args.corrected:
        parser.error("--chunk-21 requires --corrected")
    if args.mt06 and not args.corrected:
        parser.error("--mt06 requires --corrected")
    if args.home_fit and not args.mt06:
        parser.error("--home-fit requires --corrected --mt06")
    front_cal = None
    try:
        if args.mt06 and args.home_fit is None:
            from console.mt06_b.home_arm import ACTIVE_FIT

            if ACTIVE_FIT.is_file():
                selection = json.loads(ACTIVE_FIT.read_text())
                args.home_fit = ACTIVE_FIT.parent / selection["report"]
                camera_session = selection.get("front_session")
                front_cal = pipeline_front_calibration(Path(camera_session) / "settings.json" if camera_session else args.home_fit)
        elif args.home_fit and (args.home_fit.suffix == ".npz" or (args.home_fit.parent / "settings.json").is_file()):
            front_cal = pipeline_front_calibration(args.home_fit)
        angles = home_fit_angles(args.home_fit) if args.home_fit else None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"Cannot load home fit: {exc}")
    if args.run and ta.GUI_IMPORT_ERROR:
        parser.error(f"TA desktop dependencies unavailable. {ta.GUI_IMPORT_ERROR}")

    controller_type = CorrectedMacController if args.corrected else MacController
    if args.grasp_and_lift:
        controller_type = GraspLiftController
    controller = controller_type(
        {"left_arm": ("", ""), "right_arm": RIGHT}, {},
        submission=MT06_POLICY if args.mt06 else POLICY, normalized=False,
    )
    controller.front_cal = front_cal
    controller.lift_until_stopped = args.until_stopped
    controller.camera_ports = {"left_wrist": "Unused", "front": FRONT, "right_wrist": DEVICE}
    if angles is not None:
        controller.home_angles = angles
        print("MT-06 home_right policy offsets (degrees)", angles, "from", args.home_fit)
    with session_log() as log:
        if args.save:
            controller.recording_log = log
        if args.corrected:
            controller.chunk_21 = args.chunk_21
            mode_label = "21 actions · history every 5 commands" if args.chunk_21 else "5 actions · cached vision"
            if args.mt06:
                from scripts.mt06_course_policy import ROUND
                mode_label = f"MT-06 ensemble · 5 actions · round {ROUND}"
                if args.grasp_and_lift:
                    if ROUND != "30":
                        parser.error("--grasp-and-lift requires MT06_ROUND=30")
                    mode_label += " · Grasp and lift"
                    print("MT-06 closes on policy CLOSE or two aligned wrist views. Grip checks required before lift. No automatic release.")
                if args.finish_close:
                    controller.finish_close = True
                    mode_label += " · Finish close to 17%"
                    print("Lift can override policy OPEN for up to seven more commands. Stop remains active.")
            print(f"Experimental home Lift · calibrated pan and wrist · {mode_label} · standard TA timing")
            print("The wrist preview shows the camera before policy alignment. Table clearance is unverified.")
        if args.check:
            return ta.run_headless(controller, "check", "lift")
        duration = "until stopped" if args.until_stopped else "for up to 45 seconds"
        print(f"Live TA console. Lift runs {duration}. Esc stops new commands.")
        print("Home Lift uses the calibrated Reset. Opening the window does not move the arm.")
        print("Torque may stay on after Stop or close. Support the arm before Release.")
        root = ta.tk.Tk()
        window = MacConsole(root, controller)
        if args.corrected:
            root.title(f"{root.title()} · Experimental home Lift · {mode_label} · TA timing")
        if args.grasp_and_lift:
            window.status.set("Grasp and lift · Automatic grip estimate. No automatic release. Clearance unverified.")
        else:
            window.status.set("Home Lift · Calibrated Reset. Physical clearance is unverified.")
        try:
            root.mainloop()
        finally:
            controller.gate.latched.set()
            if window.port_finder:
                window.port_finder.close()
            window.cameras.close()


if __name__ == "__main__":
    raise SystemExit(main())
