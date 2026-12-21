"""Sensor-only handoff, guards and console wiring. No physical devices."""
import json
import os
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scripts import mt01_home_ta as home, mt06_course_policy as mt06
from scripts.mt06_grasp_lift import GraspAndLift, GraspStop, HoldComplete, lower_tip, plan_ascent
from scripts.verify_follower_pose import gripper
from test_mt01_home_ta import calibration


class AssistedGrip(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.events = []
        self.assist = GraspAndLift(clock=lambda: self.now, report=lambda **e: self.events.append(e))
        self.q = np.array([-15., .4, 26., 69., 12., 46.])
        self.previous = self.q.copy()
        self.frame = np.zeros((480, 640, 3), np.uint8)
        self.frame[150:330, 220:420, 0] = 220
        limits = json.loads((mt06.MODEL / "config.json").read_text())["targets"]
        self.bounds = [np.array(limits[key]) for key in ("lower", "upper", "slew")]
        self.decoder = mt06._module("gripper").BinaryGripper()
        self.step = 0

    def advance(self, jaw=24.):
        self.step += 1
        self.now += .04
        goal = self.previous.copy()
        goal[5] = self.decoder.target(goal[5], self.q[5], close=True, step=self.step-1)
        self.previous = self.assist.update(self.q, self.previous, goal, True, self.frame,
                                           self.step, self.bounds, arm_goal=goal[:5])
        self.q = self.previous.copy()
        self.q[5] = max(jaw, self.q[5])

    def test_binary_grip_then_lift_then_hold(self):
        with self.assertRaises(HoldComplete):
            for _ in range(220):
                self.advance()
                self.assertGreaterEqual(lower_tip(self.previous), 6.95)
        self.assertEqual([e["phase"] for e in self.events], ["closing", "lifting", "holding", "complete"])
        self.assertEqual([e["gripping_tight"] for e in self.events], [False, True, True, True])
        self.assertGreaterEqual(self.events[-1]["step"] - self.events[-2]["step"], 81)
        self.assertLessEqual(self.previous[-1], 24.)
        self.assist.reset()
        self.assertEqual(self.assist.phase, "approach")
        self.assertIsNone(self.assist.anchor)
        self.assertIs(self.assist.gripping_tight, False)

    def test_empty_or_jammed_grip_never_lifts(self):
        for jaw in (17., 17.65, 18.32, 42.):
            self.assist.reset()
            self.q[5] = self.previous[5] = 46.
            self.step = 0
            with self.assertRaisesRegex(GraspStop, "No tight grip"):
                for _ in range(40):
                    self.advance(jaw)
            self.assertEqual(self.assist.rise, 0)

    def test_wrist_slip_overrides_unchanged_encoder(self):
        for _ in range(24):
            self.advance()
        self.assertIs(self.assist.gripping_tight, True)
        self.frame = np.roll(self.frame, 65, axis=1)
        with self.assertRaisesRegex(GraspStop, "shifted"):
            for _ in range(6):
                self.advance()
        self.assertIs(self.assist.gripping_tight, False)
        self.assertEqual(self.events[-1]["phase"], "stopped")

    def test_transient_gap_does_not_count_as_grip(self):
        for _ in range(14):
            self.advance(20.)
        self.q[5] = 17.65
        with self.assertRaisesRegex(GraspStop, "No tight grip"):
            for _ in range(25):
                self.advance(17.65)
        self.assertEqual(self.assist.rise, 0)
        self.assertFalse(any(e["gripping_tight"] for e in self.events))

    def test_real_1744_slip_never_starts_ascent(self):
        # Recorded jaw trace at the first positive CLOSE at 74. Reproduce
        # the five-command clock and slower replan intervals of the home run.
        readings = [45.57, 45.57, 44.45, 41.10, 39.31, 36.86, 34.48, 31.72,
                    26.88, 24.87, 22.11, 20.63, 19.88, 17.94, 17.72] + [17.65] * 24
        self.q = np.array([-6.69, 10.80, 12.28, 72.02, 1.84, 46.])
        self.previous = self.q.copy()
        for self.step in range(71, 74):
            self.now += .04
            self.previous = self.assist.update(self.q, self.previous, self.q, False, self.frame,
                                               self.step, self.bounds, arm_goal=self.q[:5])
        goals = []
        with self.assertRaisesRegex(GraspStop, "No tight grip"):
            for jaw in readings:
                self.q[5] = jaw
                if self.step % 5 == 0:
                    self.now += .06
                self.advance(17.65)
                goals.append(self.previous[5])
                self.assertIs(self.assist.gripping_tight, False)
        self.assertEqual(goals[:11], [43, 40, 37, 34, 31, 28, 25, 17, 18.5, 18.5, 18.5])
        self.assertTrue(all(x == 17 for x in goals[11:]))
        self.assertEqual(self.assist.rise, 0.)
        self.assertEqual([e["phase"] for e in self.events], ["closing", "stopped"])

    def replay_1755(self, *, jaw=17.72, centered=True, moved=True):
        # Logged wrist centroids and areas, measured jaw and approximate clock.
        # Only the sensor evidence is replayed. Keep the arm at the final target.
        self.q = np.array([-16.768, .5813, 26.076, 65.338, -7.431, 46.])
        self.previous = self.q.copy()
        readings = [45.50, 45.50, 44.60, 42.22, 38.35, 36.56, 34.03, 31.20,
                    28.29, 20.55, 19.88, 19.58, 19.06, 18.17] + [jaw] * 16
        seated = (79.4, 80.8, 9187) if centered else (80.5, 104.4, 5779)
        regions = [(126.1, 75.4, 7695), (131.2, 77.8, 7625), (137.2, 78.5, 7680),
                   (80.5, 80.4, 9160) if centered else seated, seated, seated, seated]
        if not moved:
            regions = [seated] * len(regions)
        with patch("scripts.mt06_grasp_lift.wrist_patch", side_effect=regions):
            for self.step in range(96, 98):
                self.now += .04
                self.previous = self.assist.update(self.q, self.previous, self.q, False, self.frame,
                                                   self.step, self.bounds, arm_goal=self.q[:5])
            for reading in readings:
                self.q[5] = reading
                if self.step % 5 == 0:
                    self.now += .06
                self.advance(jaw)
                if self.assist.gripping_tight:
                    self.assertEqual(self.step, 116)
                    return
        self.fail("Expected lift or a stop")

    def test_1755_plateau_with_cube_then_stable_ascent(self):
        self.replay_1755()
        self.assertIs(self.assist.visual_grip, True)
        self.assertIs(self.assist.probing, True)
        json.dumps(self.events)
        # Synthetic continuation. The patch follows the hand.
        self.frame.fill(0)
        self.frame[120:420, 115:420, 0] = 220
        with self.assertRaises(HoldComplete):
            for _ in range(190):
                self.advance(17.72)
                if self.assist.probing:
                    self.assertLessEqual(self.assist.rise, 10.)
                self.assertEqual(self.previous[5], 17.)
        self.assertFalse(self.assist.probing)
        self.assertEqual(self.assist.rise, 70.)

    def test_1755_slip_stops_at_small_rise(self):
        self.replay_1755()
        with self.assertRaisesRegex(GraspStop, "shifted"):
            for _ in range(8):
                self.advance(17.72)  # Return to the smaller patch.
        self.assertLessEqual(self.assist.rise, 10.)
        self.assertFalse(self.assist.gripping_tight)

    def test_1755_empty_or_off_center_or_static_never_lifts(self):
        for variant in (dict(jaw=17.27), dict(centered=False), dict(moved=False)):
            self.assist.reset()
            with self.subTest(**variant), self.assertRaisesRegex(GraspStop, "No tight grip"):
                self.replay_1755(**variant)
            self.assertEqual(self.assist.rise, 0.)

    def test_small_rise_needs_measured_motion_and_continued_resistance(self):
        self.replay_1755()
        parked = self.q.copy()
        with patch("scripts.mt06_grasp_lift.wrist_patch", return_value=self.assist.reference):
            for _ in range(13):
                self.q = parked.copy()
                self.advance(17.72)
            self.assertTrue(self.assist.probing)
            self.assertEqual(self.assist.rise, 10.)
            self.q[5] = 17.27
            with self.assertRaisesRegex(GraspStop, "Grip feedback lost"):
                self.advance()

    def replay_1807_probe(self):
        # 18:07 home trial. Start at the seated pose and replay the recorded
        # first movement. Joint vectors include the fitted home offsets.
        self.previous = np.array([-4.77031, 6.15415, 18.44213, 71.96545, -2.55221, 17.])
        start = np.array([-4.80215, 7.56813, 18.32857, 72.07912, -2.59341, 17.796])
        self.assist.anchor = self.previous.copy()
        self.assist.open_patch = (129., 77., 7964)
        self.assist.phase = "closing"
        self.assist.patch = (79., 78., 9584)
        self.step = 105
        with patch("scripts.mt06_grasp_lift.wrist_patch", return_value=self.assist.patch):
            for _ in range(11):
                self.q = start.copy()
                self.advance(17.796)
            self.assertTrue(self.assist.probing)
            self.assertEqual(self.step, 116)
            partial = np.array([-4.80215, 7.21648, 18.06483, 75.244, -2.59341, 17.796])
            for i in range(10):
                self.q = start.copy() if i < 5 else partial.copy()
                self.advance(17.796)
                if self.step < 126:
                    self.assertLessEqual(self.assist.rise, 10.)
            self.assertAlmostEqual(self.events[-1]["measured_rise_mm"], 1.76, delta=.02)
            self.assertEqual(self.assist.probe_limit, 14.)
            self.assertTrue(self.assist.probing)
        return partial

    def test_partial_rise_with_lag_can_finish_hold(self):
        self.replay_1807_probe()
        # Hypothetical continuation with the measured joint tracking error.
        lag = np.array([-.032, 2.783, 1.91, -.378, -.041, .72])
        with (patch("scripts.mt06_grasp_lift.wrist_patch", return_value=self.assist.reference),
              self.assertRaises(HoldComplete)):
            for _ in range(200):
                self.q = self.previous + lag
                self.advance(17.72)
                self.assertEqual(self.previous[5], 17.)
        self.assertFalse(self.assist.probing)
        self.assertEqual(self.assist.rise, 70.)
        self.assertGreater(self.events[-1]["measured_rise_mm"], 60.)
        lifted = [e for e in self.events if e["phase"] == "lifting" and not e["probing"]]
        self.assertEqual(len(lifted), 1)
        self.assertGreaterEqual(lifted[0]["measured_rise_mm"], 5.)
        json.dumps(self.events)

    def test_partial_motion_cannot_be_reused_or_extend_deadline(self):
        partial = self.replay_1807_probe()
        started = self.assist.since
        with (patch("scripts.mt06_grasp_lift.wrist_patch", return_value=self.assist.reference),
              self.assertRaisesRegex(GraspStop, "Commanded 14.0 mm")):
            for _ in range(90):
                self.q = partial.copy()
                self.advance(17.796)
        self.assertLessEqual(self.now - started, 3.05)
        self.assertEqual(self.assist.rise, 14.)

    def test_probe_needs_both_joints_and_caps_unverified_travel(self):
        partial = self.replay_1807_probe()
        with patch("scripts.mt06_grasp_lift.wrist_patch", return_value=self.assist.reference):
            for changes, limit in [((.65, 0), 14.), ((.4, .4), 18.), ((.5, .5), 18.)]:
                for _ in range(5):
                    self.q = partial.copy()
                    self.q[1:3] -= changes
                    self.advance(17.796)
                self.assertEqual(self.assist.probe_limit, limit)
                self.assertTrue(self.assist.probing)
                self.assertLessEqual(self.assist.rise, 18.)

    def test_no_red_no_close(self):
        self.frame.fill(0)
        with self.assertRaisesRegex(GraspStop, "pickup window"):
            self.advance()

    def test_gap_in_feedback(self):
        self.advance()
        self.now += .3
        with self.assertRaisesRegex(GraspStop, "interrupted"):
            self.advance()

    def test_loss_during_ascent(self):
        for _ in range(22):
            self.advance()
        self.assertEqual(self.assist.phase, "lifting")
        self.q[5] = 17.
        with self.assertRaisesRegex(GraspStop, "Grip feedback lost"):
            self.advance()

    def test_path_near_wrist_limit(self):
        start = np.array([-4.3, 17.3, 3.3, 75.6, -6.3, 24.])
        path = plan_ascent(start, 70., self.bounds)
        points = np.array([(gripper(q) @ [7., 0., -94., 1.])[:3] for q in path])
        self.assertLessEqual(path[:, 3].max(), 92.)
        self.assertLess(np.max(abs(points[:, :2] - points[0, :2])), .1)
        self.assertAlmostEqual(points[-1, 2] - points[0, 2], 70., delta=.1)

    def test_wrist_close_when_policy_always_requests_open(self):
        policy = mt06.DummyPolicy(mt06.DummyPolicyConfig())
        policy.grasp_lift = self.assist
        # Fitted arm and two wrist observations from the 18:16 timeout.
        self.q = np.array([-7.8, 9.2, 15.3, 74.5, -11.3, 45.5])
        policy.previous = np.r_[self.q[:5], 46.]
        obs = dict(state={"right_arm": self.q}, images=dict(front=self.frame, wrist=self.frame),
                   prompt="lift the cube")
        chunk = np.tile(np.r_[self.q[:5], -10.], (5, 1))
        regions = [(148., 91., 5584), (146., 89., 5866), (145., 90., 5916)]
        with (patch.object(policy, "_plan", return_value=chunk),
              patch("scripts.mt06_grasp_lift.wrist_patch", side_effect=regions)):
            targets = []
            for _ in range(13):
                self.now += .04
                target = policy.get_action(obs)
                targets.append(target[5])
                self.q[:] = target
        self.assertEqual(targets, [46.] * 5 + [43., 40., 37., 34., 31., 28., 25., 17.])
        self.assertEqual(self.events[0]["close_source"], "wrist")
        self.assertTrue(policy.close)
        self.assertFalse(self.assist.gripping_tight)

    def test_pickup_requires_consecutive_aligned_views_and_low_open_jaw(self):
        q = np.array([-7.8, 9.2, 15.3, 74.5, -11.3, 45.5])
        good = (146., 89., 5866)
        for bad in (None, (146., 89., 3000), (160., 89., 5866), (146., 110., 5866)):
            for region in (good, bad, good):
                self.assist.patch = region
                self.assertFalse(self.assist.pickup_ready(q))
            self.assist.reset()
        self.assist.patch = good
        for invalid in (np.r_[q[:5], 24.], np.r_[q[0], -10., q[2:]]):
            self.assertFalse(self.assist.pickup_ready(q))
            self.assertFalse(self.assist.pickup_ready(invalid))
        self.assertFalse(self.assist.pickup_ready(q))
        self.assist.patch = (120., 89., 5866)
        self.assertFalse(self.assist.pickup_ready(q))

    def test_single_close_survives_replans_and_updates_model_state(self):
        policy = mt06.DummyPolicy(mt06.DummyPolicyConfig())
        policy.grasp_lift = self.assist
        obs = dict(state={"right_arm": self.q}, images=dict(front=self.frame, wrist=self.frame),
                   prompt="lift the cube")
        seen = []

        def plan(task, q, frames):
            seen.append(policy.close)
            chunk = np.tile(q, (5, 1))
            chunk[:, 5] = -1
            if policy.step == 0:
                chunk[4, 5] = 1
            return chunk

        with patch.object(policy, "_plan", plan), self.assertRaises(HoldComplete):
            seq = []
            previous = self.q[5]
            for step in range(220):
                self.now += .04
                target = policy.get_action(obs)
                expected = self.decoder.target(previous, self.q[5], close=step >= 4, step=step)
                self.assertAlmostEqual(target[5], expected, places=5)
                previous = target[5]
                seq.append(target[5])
                self.q[:] = target
                self.q[5] = max(24., target[5])
        self.assertEqual(seq[4:12], [43, 40, 37, 34, 31, 28, 25, 17])
        self.assertTrue(all(x <= 24 for x in seq[12:]))
        self.assertEqual(seen, [False] + [True] * (len(seen) - 1))
        self.assertEqual(self.assist.phase, "complete")
        self.assertIs(self.assist.gripping_tight, True)
        policy.reset()
        self.assertFalse(policy.close)
        self.assertIs(self.assist.gripping_tight, False)
        self.assertEqual(self.assist.phase, "approach")


class ConsoleMode(unittest.TestCase):
    def setUp(self):
        self.controller = home.GraspLiftController(
            {"right_arm": home.RIGHT}, {}, submission=home.MT06_POLICY, normalized=False)
        self.controller.camera_ports = {"front": home.FRONT, "right_wrist": home.DEVICE}

    def test_guard_rejects_other_tasks_and_units_before_open(self):
        c = self.controller
        with patch.object(c, "open_robots", side_effect=AssertionError("device access")):
            with self.assertRaises(ValueError):
                c.execute("run", "stack")
            c.normalized = True
            with self.assertRaises(ValueError):
                c.execute("check", "lift")

    def test_stale_frames_and_stop(self):
        c = self.controller
        now = time.monotonic()
        c.frames.update({home.FRONT: (now, None), home.DEVICE: (now-.2, None)})
        with self.assertRaisesRegex(GraspStop, "160 ms"):
            c.camera_samples(home.ta.TASKS["lift"])
        c.gate.latched.set()
        robot = Mock()
        with self.assertRaises(home.ta.Stopped):
            c.send_policy_target("right_arm", robot, np.zeros(6))
        robot.send_action.assert_not_called()

    def test_console_shows_binary_estimate(self):
        c = self.controller
        window = home.MacConsole.__new__(home.MacConsole)
        window.controller = c
        window.busy = True
        window.status = Mock()
        window.displayed_actions = c.action_values
        for phase, tight in (("closing", False), ("lifting", True), ("holding", True)):
            c.report_grasp(phase=phase, step=42, gripping_tight=tight)
            window.show_actions()
            self.assertIn("yes" if tight else "no", window.status.set.call_args.args[0])

    def test_launcher(self):
        launcher = home.ROOT / "MT-06 Round 30 TA Console.command"
        env = dict(os.environ, MT01_PYTHON="/bin/echo")
        result = subprocess.run([launcher, "--grasp-and-lift", "--check"], env=env, capture_output=True,
                                text=True, check=True)
        self.assertIn("--check --corrected --mt06 --grasp-and-lift", result.stdout)
        bad = subprocess.run([launcher, "--finish-close", "--grasp-and-lift"], env=env, capture_output=True)
        self.assertNotEqual(bad.returncode, 0)

    def test_check_and_run_with_fake_follower_and_clock(self):
        self.run_fake_follower(jaw=24.)

    def test_weak_grip_stops_in_console_loop(self):
        self.run_fake_follower(jaw=17.3)

    def run_fake_follower(self, jaw):
        c = self.controller
        robot = Mock()
        robot.calibration = calibration()
        robot.send_action.side_effect = lambda action: action
        c.open_robots = Mock(side_effect=lambda sides, robots, **kw: robots.update(right_arm=robot))
        c.camera_samples = Mock()
        frame = np.zeros((480, 640, 3), np.uint8)
        frame[150:330, 220:420, 0] = 220
        c.images = Mock(return_value={"wrist": frame, "front": frame})
        offset = c.lift_offset(c.base_offset())
        position = np.array(home.HOME_LIFT_START) - offset
        c.read_state = Mock(side_effect=lambda robots: {"right_arm": position.copy()})
        phases = []

        def fake_loop(observe, predict, send, wait, **kwargs):
            policy = c.policy.policy.policy
            now = 0.
            policy.grasp_lift.clock = lambda: now
            position[:] = np.array([-15., .4, 26., 69., 12., 46.]) - offset

            def pulse(task, q, frames):
                plan = np.tile(q, (5, 1))
                plan[:, 5] = -1
                if policy.step == 0:
                    plan[4, 5] = 1
                return plan

            policy._plan = pulse
            for _ in range(220):
                now += .04
                goal = predict(observe())
                send(goal)
                position[:] = goal
                position[5] = max(jaw, position[5])
                phases.append(c.grasp_phase)
            self.fail("Hold did not end the run")

        with (patch.object(mt06, "ROUND", "30"),
              patch.object(home.ta, "run_lift", fake_loop),
              patch("scripts.mt01_wrist_projection.remap_wrist", side_effect=lambda image, grid: image)):
            self.assertIn("passed", c.execute("check", "lift"))
            robot.send_action.assert_not_called()
            if jaw < 18.5:
                with self.assertRaisesRegex(GraspStop, "No tight grip"):
                    c.execute("run", "lift")
                self.assertNotIn("lifting", phases)
            else:
                self.assertIn("Arm hold complete", c.execute("run", "lift"))
                self.assertIn("lifting", phases)
                self.assertIn("holding", phases)
        self.assertFalse(c.gripping_tight)
        self.assertEqual(len(phases), robot.send_action.call_count)
        self.assertLessEqual(robot.send_action.call_args.args[0]["gripper.pos"], 24.)
        robot.bus.disconnect.assert_called_with(disable_torque=False)

    def test_opens_idle_with_assisted_adapter(self):
        with (tempfile.TemporaryDirectory() as d,
              patch.object(home, "ROOT", Path(d)),
              patch.object(mt06, "ROUND", "30"),
              patch("sys.argv", ["home", "--run", "--corrected", "--mt06", "--grasp-and-lift"]),
              patch.object(home.ta, "GUI_IMPORT_ERROR", None),
              patch.object(home.ta, "tk", create=True),
              patch.object(home, "MacConsole") as window,
              patch.object(home.ta.Controller, "execute", side_effect=AssertionError("auto-start"))):
            home.main()
            root, controller = window.call_args.args
            self.assertIn("Grasp and lift", root.title.call_args.args[0])
            self.assertIsInstance(controller, home.GraspLiftController)
            controller.policy.reset("lift")
            p = controller.fitted_lift(controller.policy.policy, controller.base_offset())
            self.assertIsInstance(p.policy.grasp_lift, GraspAndLift)
