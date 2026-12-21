"""Exercise the TA entry point without opening cameras, serial ports or a window."""

import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from scripts import mt01_home_ta as home


def calibration():
    profile = json.loads((home.D / "installed-home-right.json").read_text())
    return {joint: SimpleNamespace(**entry) for joint, entry in profile.items()}


class LiftAngles(unittest.TestCase):
    def test_home_right_fit_is_absolute_and_requires_validation(self):
        from console.mt06_b import home_arm as arm

        manual = np.array(arm.settings()["manual_deg"])
        angles = manual + [1, -.4, .3, -.1]
        data = dict(joints=arm.NAMES, manual_deg=manual.tolist(), fitted_deg=angles.tolist(),
                    improves_held_out_mean=True, span_deg=arm.FIT_LIMITS.span_deg,
                    per_pose_rms_mm=[[4, 1]] * arm.FIT_LIMITS.min_views)
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "comparison.json"
        path.write_text(json.dumps(data))
        wrapper = home.CorrectedLift(self.model, self.ctrl.base_offset(), ensemble=True,
                                     home_angles=home.home_fit_angles(path))
        delta = np.r_[angles, 0, 0]
        self.model.step = 1
        self.model.stride = 5
        self.model.get_action.return_value = self.pose + delta + 1
        result = wrapper.get_action({"state": {"right_arm": self.pose}})
        np.testing.assert_allclose(self.model.get_action.call_args.args[0]["state"]["arm"], self.pose + delta)
        np.testing.assert_allclose(result, self.pose + 1)
        for field, value in [("improves_held_out_mean", False), ("fitted_deg", [1, 2]),
                             ("fitted_deg", [0, 0, 0, float("nan")]), ("per_pose_rms_mm", [[5, 6]] * 12)]:
            path.write_text(json.dumps({**data, field: value}))
            with self.assertRaises(ValueError):
                home.home_fit_angles(path)

    def setUp(self):
        self.ctrl = home.MacController(
            {"right_arm": home.RIGHT}, {}, submission=home.POLICY, normalized=False
        )
        self.task = home.ta.TASKS["lift"]
        self.pose = np.array(self.task.homes["right_arm"], dtype=np.float32)
        self.robot = SimpleNamespace(calibration=calibration())
        self.ctrl.images = Mock(return_value={})
        self.ctrl.read_state = Mock(return_value={"right_arm": self.pose})
        self.model = Mock()
        self.ctrl.policy.policy = self.model
        self.ctrl.policy.mode = "single_arm"
        self.ctrl.policy.normalized = False

    def observe(self, first=True):
        return self.ctrl.observation("lift", self.task, {"right_arm": self.robot}, require_home=first)

    def test_correct_history_and_every_target_once_before_ta_limits(self):
        offset = np.array([6.34070656, -4.3, -5.1, -0.8, 0, 0])
        initial = self.pose.copy()
        for i in range(7):
            self.pose[0] = initial[0] + i / 10
            obs = self.observe(first=i == 0)
            expected = self.pose + [0.2, 0.1, -2.0, 1.9, 0.3, 5]
            self.model.get_action.return_value = expected + offset
            sent = self.ctrl.action(obs, 1)[0]
            inputs = self.model.get_action.call_args.args[0]["state"]
            np.testing.assert_allclose(inputs["right_arm"], self.pose + offset)
            self.assertIs(inputs["arm"], inputs["right_arm"])
            np.testing.assert_allclose(sent, expected, atol=1e-5)
            np.testing.assert_allclose(self.ctrl.action_values["right_arm"].raw, expected, atol=1e-5)
            np.testing.assert_array_equal(obs["state"]["right_arm"], self.pose)
        # A negative shoulder offset now takes +99 past +100. Exercise both
        # limits and an in-range target to catch a second conversion or clipping.
        for requested, raw, limited in ((99, 103.3, 100), (-106, -101.7, -100), (-99, -94.7, -94.7)):
            self.model.get_action.return_value = np.array([0, requested, 0, 0, 0, 46])
            target = self.ctrl.action(self.observe(False), 1)[0]
            self.assertAlmostEqual(self.ctrl.action_values["right_arm"].raw[1], raw, places=4)
            self.assertAlmostEqual(target[1], limited, places=4)

    def test_identity_and_calibration_scope(self):
        self.ctrl.arms["right_arm"] = ("lab", "lab_right")
        self.observe()
        self.assertIs(self.ctrl.policy.policy, self.model)
        self.ctrl.arms["right_arm"] = home.RIGHT
        self.robot.calibration["elbow_flex"].homing_offset += 1
        with self.assertRaisesRegex(ValueError, "home_right calibration"):
            self.observe()
        self.ctrl.submission = Path("other.py")
        self.observe()
        self.assertIs(self.ctrl.policy.policy, self.model)

    def test_check_then_run_uses_fresh_fitted_policy(self):
        created = []

        def make_policy(config):
            policy = Mock()
            policy.get_action.side_effect = lambda obs: obs["state"]["right_arm"].copy()
            created.append(policy)
            return policy

        self.ctrl.policy.module = SimpleNamespace(DummyPolicyConfig=dict, DummyPolicy=make_policy)
        self.robot.bus = Mock()
        self.robot.configure = Mock()
        self.robot.send_action = Mock(side_effect=lambda action: action)
        self.ctrl.camera_samples = Mock()
        self.ctrl.open_robots = Mock(side_effect=lambda sides, robots, **kw: robots.update(right_arm=self.robot))

        def one_step(observe, predict, send, wait, **kwargs):
            send(predict(observe()))

        with patch.object(home.ta, "run_lift", one_step):
            self.ctrl.execute("check", "lift")
            self.robot.send_action.assert_not_called()
            self.ctrl.execute("run", "lift")
        self.assertEqual(len(created), 2)
        for policy in created:
            policy.get_action.assert_called_once()
            q = policy.get_action.call_args.args[0]["state"]["right_arm"]
            np.testing.assert_allclose(q - self.pose, [6.341, -4.3, -5.1, -0.8, 0, 0], atol=0.001)
        self.robot.send_action.assert_called_once()
        action = self.robot.send_action.call_args.args[0]
        np.testing.assert_allclose([action[f"{j}.pos"] for j in home.ta.JOINTS], self.pose)


class HomeReset(unittest.TestCase):
    def setUp(self):
        self.ctrl = home.CorrectedMacController(
            {"right_arm": home.RIGHT}, {}, submission=home.POLICY, normalized=False
        )
        self.task = home.ta.TASKS["lift"]
        self.state = np.array(self.task.homes["right_arm"], dtype=float)
        self.keys = [f"{name}.pos" for name in home.ta.JOINTS]
        self.path = []

        def move(action):
            old = self.state.astype(np.float32)  # Controller.read_state uses float32 feedback.
            for name, value in action.items():
                self.state[self.keys.index(name)] = value
            self.assertTrue(np.all(abs(self.state - old) <= home.ta.RESET_STEP + 1e-6))
            self.path.append(self.state.copy())
            return action

        robot = SimpleNamespace(
            bus=Mock(), calibration=calibration(), send_action=Mock(side_effect=move),
            get_observation=lambda: dict(zip(self.keys, self.state)),
        )
        self.robot = robot
        self.robots = {"right_arm": robot}
        self.ctrl.gate.latched.wait = Mock()

    def test_reset_and_policy_use_inverse_coordinates_for_both_home_modes(self):
        original = self.task.homes["right_arm"]
        for cls, pan in ((home.MacController, 2.3793), (home.CorrectedMacController, .3793)):
            ctrl = cls({"right_arm": home.RIGHT}, {}, submission=home.POLICY, normalized=False)
            ctrl.camera_ports = {"front": home.FRONT, "right_wrist": home.DEVICE}
            base = ctrl.base_offset(self.robot)
            pose = ctrl.reset_task(self.task, base).homes["right_arm"]
            np.testing.assert_allclose(pose, [pan, -87.93, 90.31, 68.10, 7.87, 22.37], atol=.001)
            from scripts.mt01_course_policy import DummyPolicy, DummyPolicyConfig

            model = ctrl.fitted_lift(DummyPolicy(DummyPolicyConfig()), base)
            np.testing.assert_allclose(pose + model.offset, home.HOME_LIFT_START)
        self.assertEqual(self.task.homes["right_arm"], original)

    def test_reset_uses_compensated_target_and_observation_verifies_same_reference(self):
        with patch.object(home.ta, "log_run") as log:
            self.ctrl.home(self.task, self.robots)
            self.assertEqual(log.call_args.args[0], "mt01_reset_result")
            np.testing.assert_array_less(np.abs(log.call_args.kwargs["error"]), home.ta.RESET_TOLERANCE + 1e-5)
        self.assertLess(self.state[0], 3.4)
        self.assertEqual(self.robot.bus.enable_torque.call_count, 6)
        self.ctrl.images = Mock(return_value={})
        self.ctrl.policy.policy = Mock(spec=home.FittedLift)
        # Inside the course tolerance but outside it relative to the local target.
        self.state[0] = 24
        with self.assertRaisesRegex(RuntimeError, "Starting pose mismatch"):
            self.ctrl.observation("lift", self.task, self.robots, require_home=True)

    def test_stalled_elbow_matches_ta_reset_at_calibrated_target(self):
        # Last recorded Reset. Simulate an elbow that stays put while the
        # other joints follow their commands.
        pose = [.83516, -88.79121, 96.21978, 65.49451, 8.04396, 49.44155]
        move = self.robot.send_action.side_effect
        self.robot.send_action.side_effect = lambda action: move(
            {key: val for key, val in action.items() if key != "elbow_flex.pos"}
        )
        fitted = self.ctrl.reset_task(self.task, self.ctrl.base_offset())
        self.state[:] = pose
        home.ta.Controller.home(self.ctrl, fitted, self.robots)
        expected = self.path.copy()
        self.state[:] = pose
        self.path.clear()
        self.ctrl.home(self.task, self.robots)
        np.testing.assert_allclose(self.path, expected)
        self.assertAlmostEqual(self.state[2], pose[2])
        self.assertAlmostEqual(self.state[5], fitted.homes["right_arm"][5], places=4)
        self.ctrl.images = Mock(return_value={})
        self.ctrl.policy.policy = Mock(spec=home.FittedLift)
        self.ctrl.observation("lift", self.task, self.robots, require_home=True)

    def test_stall_outside_ta_home_tolerance_still_stops(self):
        self.state[:] = [.84, -88.79, 77., 65.49, 8.04, 49.44]
        self.robot.send_action.side_effect = None
        with self.assertRaisesRegex(RuntimeError, "Reset stalled.*elbow flex"):
            self.ctrl.home(self.task, self.robots)

    def test_return_from_extended_pose_has_clearance_and_obeys_stop(self):
        from scripts.lift_reset_path import clearance

        bias = self.ctrl.lift_offset(self.ctrl.base_offset())
        self.state[:] = np.array([9.88, 13.28, .57, 87.55, 2.15, 45.50]) - bias
        self.ctrl.home(self.task, self.robots)
        self.assertGreater(clearance(self.path, bias)["fitted"]["min_mm"], 5.)
        self.assertLess(self.state[0], 3.4)
        self.state[:] = np.array([13.22, 11.08, -13.85, 88.61, 10.51, 45.50]) - bias
        self.path.clear()
        self.ctrl.gate.latched.wait.side_effect = lambda _: self.ctrl.gate.latched.set()
        with self.assertRaises(home.ta.Stopped):
            self.ctrl.home(self.task, self.robots)
        self.assertEqual(len(self.path), 2)  # initial hold and one increment

    def test_application_scope_and_wrong_calibration_before_hold(self):
        self.robot.calibration["shoulder_pan"].homing_offset += 1
        with self.assertRaisesRegex(ValueError, "home_right calibration"):
            self.ctrl.home(self.task, self.robots)
        self.robot.send_action.assert_not_called()
        self.robot.bus.enable_torque.assert_not_called()
        with patch.object(home.ta.Controller, "home") as standard:
            for name in ("stack", "sort"):
                self.ctrl.home(home.ta.TASKS[name], self.robots)
                standard.assert_called_with(home.ta.TASKS[name], self.robots)
            self.ctrl.arms["right_arm"] = ("lab", "lab_right")
            self.ctrl.home(self.task, self.robots)
            standard.assert_called_with(self.task, self.robots)
            self.ctrl.arms["right_arm"] = home.RIGHT
            self.ctrl.submission = Path("other.py")
            self.ctrl.home(self.task, self.robots)
            self.assertEqual(standard.call_count, 4)

    def test_target_column_uses_reset_coordinates_only_when_idle(self):
        window = home.MacConsole.__new__(home.MacConsole)
        window.controller = self.ctrl
        window.displayed_actions = None
        window.task = Mock()
        window.task.get.return_value = "lift"
        window.action_table = Mock()
        with patch.object(home.ta.Console, "show_actions"):
            window.show_actions()
            window.action_table.set.assert_any_call("right_arm:shoulder_pan", "target", "0.4")
            window.action_table.reset_mock()
            self.ctrl.action_values = {"right_arm": Mock()}
            window.show_actions()
            window.action_table.set.assert_not_called()


class GripPlans(unittest.TestCase):
    def test_numeric_region_uses_rgb_and_normalized_pixel_centers(self):
        image = np.zeros((144, 192, 3), np.uint8)
        image[20:40, 35:65, 2] = 220
        self.assertIsNone(home.red_region(image))
        image[90:100, 100:120, 0] = 200
        image[10, 10, 0] = 255
        before = image.copy()
        region = home.red_region(image)
        self.assertEqual(region["pixels"], 200)
        np.testing.assert_allclose(region["xy"], [110 / 192, 95 / 144])
        np.testing.assert_array_equal(image, before)

    def test_trace_is_observational_for_cached_steps_and_replans(self):
        from scripts.mt01_course_policy import DummyPolicy, DummyPolicyConfig

        model = DummyPolicy(DummyPolicyConfig())
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        observation = {
            "images": {"front": frame, "wrist": frame},
            "state": {"right_arm": np.array([3, -6, 31, 65, 5, 46], dtype=np.float32)},
            "prompt": "lift the cube",
        }
        expected = np.stack([model.get_action(observation) for _ in range(10)])
        model.reset()
        with patch.object(home.ta, "log_run") as log:
            handle = home.trace_grip_plans(model)
            actual = []
            for step in range(10):
                actual.append(model.get_action(observation))
                event = log.call_args
                self.assertEqual(event.args, ("mt01_grip_plan",))
                self.assertEqual(event.kwargs["first_step"], step // 5 * 5 + 1)
                self.assertEqual(event.kwargs["stride"], 5)
                self.assertIsNone(event.kwargs["red_region_front"])
                self.assertIsNone(event.kwargs["red_region_wrist"])
                logits = event.kwargs["close_logits"]
                self.assertEqual(len(logits), 30)
                self.assertEqual(model.close, logits[step % 5] > 0)
                np.testing.assert_array_equal(model.chunk[:, 5], logits[:5])
            self.assertEqual(log.call_count, 2)
            handle.remove()
        np.testing.assert_array_equal(actual, expected)


class Cameras(unittest.TestCase):
    def test_only_corrected_workers_set_one_rawvideo_output_thread(self):
        for controller in (home.MacController, home.CorrectedMacController):
            for path in (home.FRONT, home.DEVICE):
                with self.subTest(controller=controller, camera=path):
                    workers = controller.camera_workers(SimpleNamespace(frames={}, front_cal=None, grasp_and_lift=False))
                    stop = Mock()
                    stop.is_set.side_effect = [False, True]
                    stop.wait.return_value = True
                    with (
                        patch("scripts.align_iphone.ffmpeg", return_value="ffmpeg"),
                        patch("scripts.align_iphone.subprocess.Popen") as popen,
                        patch("scripts.align_iphone.threading.Thread"),
                    ):
                        workers.capture_frame(path, None, workers.frames, stop)
                    args = popen.call_args.args[0]
                    self.assertEqual(args[-3:], ["-f", "rawvideo", "pipe:1"])
                    if controller is home.CorrectedMacController:
                        self.assertEqual(args[-5:-3], ["-threads:v", "1"])
                        self.assertGreater(args.index("-threads:v"), args.index("-i"))
                    else:
                        self.assertNotIn("-threads:v", args)

    def test_only_real_frames_update_the_ta_timestamp(self):
        for path, shape in ((home.FRONT, (720, 1280, 3)), (home.DEVICE, (480, 640, 3))):
            with self.subTest(path=path):
                video = Mock()
                video.latest = (123.5, np.full(shape, (1, 2, 3), np.uint8))
                video.process.poll.return_value = None
                latest = {}
                stop = Mock()
                stop.is_set.side_effect = [False, True]

                def wait(_interval):
                    if path not in latest:
                        return False
                    stamp, frame = latest[path]
                    self.assertEqual(stamp, 123.5)
                    self.assertEqual(frame.shape, (480, 640, 3))
                    np.testing.assert_array_equal(frame[240, 320], [1, 2, 3])
                    return True

                stop.wait.side_effect = wait
                with patch.object(home, "LocalVideo", return_value=video):
                    home.capture(path, None, latest, stop)
                self.assertEqual(latest, {})
                video.close.assert_called_once()


class Launcher(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        from console.mt06_b import home_arm

        self.enterContext(patch.object(home_arm, "ACTIVE_FIT", self.folder / "active-fit.json"))
        self.enterContext(patch.object(home, "ROOT", self.folder))
        self.enterContext(patch.object(home, "LocalVideo", side_effect=AssertionError("real feed")))
        self.enterContext(patch("serial.Serial", side_effect=AssertionError("real serial port")))

    def test_ta_option_routes_only_the_requested_operation(self):
        # Isolate the shell script from the real device launchers even if routing regresses.
        script = self.folder / "MT-01 Home Lift.command"
        script.write_bytes((home.POLICY.parents[1] / script.name).read_bytes())
        env = {"MT01_PYTHON": "/bin/echo"}
        for option in ("--run", "--check"):
            result = subprocess.run(
                ["sh", str(script), option, "--ta"], env=env, text=True, capture_output=True, check=True
            )
            self.assertEqual(result.stdout.strip(), f"-u -m scripts.mt01_home_ta {option}")
            corrected = subprocess.run(
                ["sh", str(script), option, "--ta", "--corrected"],
                env=env, text=True, capture_output=True, check=True,
            )
            self.assertEqual(corrected.stdout.strip(), f"-u -m scripts.mt01_home_ta {option} --corrected")
            extended = subprocess.run(
                ["sh", str(script), option, "--ta", "--corrected", "--chunk-21"],
                env=env, text=True, capture_output=True, check=True,
            )
            self.assertEqual(extended.stdout.strip(), f"-u -m scripts.mt01_home_ta {option} --corrected --chunk-21")
            ensemble = subprocess.run(
                ["sh", str(script), option, "--ta", "--corrected", "--mt06"],
                env=env, text=True, capture_output=True, check=True,
            )
            self.assertEqual(ensemble.stdout.strip(), f"-u -m scripts.mt01_home_ta {option} --corrected --mt06")
        for args in (["--run", "--typo"], ["--check", "--run", "--ta"], ["--ta", "--ta"],
                     ["--run", "--ta", "--mt06"], ["--run", "--ta", "--corrected", "--mt06", "--chunk-21"],
                     ["--run", "--ta", "--chunk-21"], ["--run", "--ta", "--corrected", "--chunk-30"],
                     ["--run", "--corrected"], ["--run", "--ta", "--corrected", "extra"]):
            result = subprocess.run(["sh", str(script), *args], env=env, capture_output=True)
            self.assertEqual(result.returncode, 2)

    def test_run_opens_ta_gui_without_starting_an_operation(self):
        with (
            patch("sys.argv", ["home", "--run"]),
            patch.object(home.ta, "GUI_IMPORT_ERROR", None),
            patch.object(home.ta, "tk", create=True),
            patch.object(home, "MacConsole") as window,
            patch.object(home.ta.Controller, "execute", side_effect=AssertionError("auto-start")),
        ):
            window.return_value.port_finder = None
            home.main()
        root, controller = window.call_args.args
        root.mainloop.assert_called_once()
        self.assertIsNone(controller.simulation)
        self.assertFalse(controller.normalized)
        self.assertEqual(controller.arms, {"left_arm": ("", ""), "right_arm": home.RIGHT})
        self.assertEqual(controller.submission, home.POLICY)
        self.assertIs(controller.camera_workers().capture_frame, home.capture)
        for method in ("open_robots", "camera_samples", "move_to_reset_targets", "run_lift", "release_torque"):
            self.assertIs(getattr(type(controller), method), getattr(home.ta.Controller, method))
        window.return_value.cameras.close.assert_called_once()

    def test_corrected_run_opens_idle_with_existing_ta_controls(self):
        with (
            patch("sys.argv", ["home", "--run", "--corrected"]),
            patch.object(home.ta, "GUI_IMPORT_ERROR", None),
            patch.object(home.ta, "tk", create=True),
            patch.object(home, "MacConsole") as window,
            patch.object(home.ta.Controller, "execute", side_effect=AssertionError("auto-start")),
        ):
            home.main()
        root, controller = window.call_args.args
        self.assertIsInstance(controller, home.CorrectedMacController)
        self.assertIn("Experimental", root.title.call_args.args[0])
        for method in ("open_robots", "camera_samples", "send", "move_to_reset_targets", "release_torque"):
            self.assertIs(getattr(type(controller), method), getattr(home.ta.Controller, method))
        window.return_value.cameras.close.assert_called_once()

    def test_ta_check_runs_real_policy_without_motor_commands(self):
        self.check_logged_readiness([])

    def test_corrected_check_runs_real_policy_without_motor_commands(self):
        self.check_logged_readiness(["--corrected"])

    def test_long_chunk_check_runs_real_policy_without_motor_commands(self):
        self.check_logged_readiness(["--corrected", "--chunk-21"])

    def test_mt06_readiness_runs_ensemble_without_motor_commands(self):
        self.check_logged_readiness(["--corrected", "--mt06"])

    def check_logged_readiness(self, options):
        robot = Mock(spec=["get_observation", "bus", "calibration"])
        robot.calibration = calibration()
        robot.bus = Mock(spec=["disconnect"])
        pose = home.ta.TASKS["lift"].homes["right_arm"]
        robot.get_observation.return_value = dict(zip((f"{j}.pos" for j in home.ta.JOINTS), pose))

        def publish(path, _format, latest, stop, *, single_thread_output=False):
            self.assertEqual(single_thread_output, bool(options))
            image = np.zeros((480, 640, 3), np.uint8)
            while not stop.is_set():
                latest[path] = (time.monotonic(), image)
                stop.wait(0.03)

        def open_robots(sides, robots, *, normalized):
            self.assertEqual(list(sides), ["right_arm"])
            self.assertFalse(normalized)
            robots["right_arm"] = robot

        with (
            patch("sys.argv", ["home", "--check", *options]),
            patch.object(home, "capture", publish),
            patch.object(home.ta.Controller, "open_robots", side_effect=open_robots),
        ):
            self.assertEqual(home.main(), 0)
        robot.bus.disconnect.assert_called_once_with(disable_torque=False)
        report = next(self.folder.glob("runs/console-v2/home-ta-*.jsonl"))
        rows = [json.loads(line) for line in report.read_text().splitlines()]
        events = [row["event"] for row in rows]
        ensemble = "--mt06" in options
        prefix = "mt06" if ensemble else "mt01"
        if options:
            correction = rows[events.index(f"{prefix}_home_correction")]
            self.assertEqual(correction["wrist_plane_mm"], 110)
            self.assertEqual(correction["pan_delta_deg"], 2.0)
            self.assertEqual(correction["video_output_threads"], 1)
            self.assertEqual(correction["max_hz"], 30)
            self.assertEqual(correction["timing"], "ta_post_send_wait")
            self.assertEqual(correction["reuse_image_features"], not ensemble and "--chunk-21" not in options)
            self.assertEqual(correction["history_spacing"], 5)
            self.assertEqual(correction["stride"], 21 if "--chunk-21" in options else 5)
        else:
            self.assertNotIn("mt01_home_correction", events)
        self.assertEqual(events.count("policy_angle_offset"), 1)
        offsets = rows[events.index("policy_angle_offset")]["degrees"]
        expected_pan = 8.341 if options else 6.341
        np.testing.assert_allclose(offsets, [expected_pan, -4.3, -5.1, -0.8, 0.0], atol=0.001)
        np.testing.assert_allclose(rows[events.index("measured")]["joints"]["right_arm"], pose)
        self.assertEqual(events.count(f"{prefix}_grip_plan"), 1)
        plan = rows[events.index(f"{prefix}_grip_plan")]
        self.assertEqual((plan["first_step"], plan["stride"]), (1, 21 if "--chunk-21" in options else 5))
        if ensemble:
            self.assertEqual(len(plan["close_logits"]), 5)
            self.assertEqual(plan["member"], 2)
            self.assertEqual(rows[events.index("mt06_ensemble")]["wrist_view"], "mt06_left")
            self.assertNotIn("mt01_grip_plan", events)
        else:
            self.assertEqual(len(plan["close_logits"]), 30)
            for key in ("red_xy_front", "red_xy_wrist"):
                self.assertEqual(len(plan[key]), 2)
                self.assertTrue(all(0 <= n <= 1 for n in plan[key]))
        self.assertIn("policy_targets", events)
        self.assertNotIn("command_sent", events)
        self.assertEqual(events[-1], "operation_finished")
