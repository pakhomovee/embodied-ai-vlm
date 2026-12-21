"""No ports, real clocks, cameras or motor commands."""

import json
import unittest
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import torch

from scripts import mt01_home_ta as home
from scripts.mt01_course_policy import DummyPolicy, DummyPolicyConfig
from scripts.mt01_lift_timing import RollingVision
from scripts.mt01_wrist_projection import FIT, wrist_grid


class RollingInputs(unittest.TestCase):
    def test_only_exact_overlap_reuses_features(self):
        encoder = torch.nn.Module()
        encoder.images = Mock(side_effect=lambda rgb: rgb.float())
        cached = RollingVision(encoder)
        first = torch.arange(4).view(1, 4, 1)
        second = first + 1
        different = first + 2
        different[:, 1] = 100
        for rgb in (first, second, different):
            self.assertTrue(torch.equal(cached.images(rgb), rgb.float()))
        self.assertEqual([call.args[0].shape[1] for call in encoder.images.call_args_list], [4, 1, 4])

    def test_matches_fully_recomputed_plans_and_actions_with_aligned_inputs(self):
        profile = json.loads((home.D / "installed-home-right.json").read_text())
        offset = home.home_correction(profile)
        model = DummyPolicy(DummyPolicyConfig())
        fit = json.loads(FIT.read_text())
        grid = wrist_grid(json.loads(home.LENS.read_text()), {**fit, "projection_plane_z_mm": -110})
        samples = []
        rng = np.random.default_rng(116)
        for i in range(6):
            front, wrist = rng.integers(0, 256, (2, 480, 640, 3), dtype=np.uint8)
            samples.append((front, wrist, cv.remap(wrist, grid, None, cv.INTER_LINEAR,
                                                   borderMode=cv.BORDER_REPLICATE)))
        plans = []
        model.model.register_forward_hook(lambda _, inputs, out: plans.append(out[0].clone()))

        def commands(policy, column):
            for step in range(30):
                q = np.array([3, -6, 31, 65, 5, 35 + step / 3], np.float32)
                sample = samples[step // 5]
                images = {"front": sample[0], "wrist": sample[column]}
                action = policy.get_action(dict(images=images, state={"right_arm": q}, prompt="lift the cube"))
                self.assertIs(images["wrist"], sample[column])
                yield action

        expected = list(commands(home.FittedLift(model, offset + [2., 0, 0, 0, 0, 0]), 2))
        model.reset()
        corrected = home.CorrectedLift(model, offset)
        self.assertEqual(corrected.plane_mm, 110)
        actual = list(commands(corrected, 1))
        self.assertEqual(len(plans), 12)
        np.testing.assert_array_equal(actual, expected)
        for left, right in zip(plans[:6], plans[6:]):
            torch.testing.assert_close(left, right, rtol=0, atol=0)


class Timing(unittest.TestCase):
    def setUp(self):
        self.now = 0.
        self.ctrl = home.CorrectedMacController({"right_arm": home.RIGHT}, {}, submission=home.POLICY,
                                               normalized=False)
        self.ctrl.policy.policy = Mock(spec=home.CorrectedLift)
        self.gate = self.ctrl.gate
        self.gate.latched.wait = self.elapse
        self.sent = []
        self.reads = []

    def elapse(self, seconds):
        self.now += seconds

    def drive(self, predict, *, seconds=.30):
        def observe(*args):
            self.gate.check()
            self.reads.append(self.now)
            return len(self.sent)

        def action(i, count):
            predict(i)
            target = np.full(6, i)
            self.ctrl.action_values["right_arm"] = home.ta.ActionValues(target, target)
            return [target]

        def record(values):
            self.sent.append((values["shoulder_pan.pos"], self.now))
            return values

        robot = Mock()
        robot.send_action.side_effect = record
        timer = Mock(monotonic=lambda: self.now)
        with (
            patch("lift_loop.time", timer),
            patch.object(home, "time", timer),
            patch.object(home.ta, "TASK_RUN_SECONDS", seconds),
            patch.object(self.ctrl, "observation", side_effect=observe),
            patch.object(self.ctrl, "action", side_effect=action),
            patch.object(self.ctrl, "camera_samples"),
        ):
            self.ctrl.run_lift({"right_arm": robot}, home.ta.TASKS["lift"])

    def test_full_ta_wait_before_every_read_including_first_read_of_next_plan(self):
        def predict(i):
            self.elapse(.075 if i == 5 else .001)
            return i

        self.drive(predict, seconds=.52)
        self.assertGreater(len(self.sent), 9)
        self.assertEqual([a for a, _ in self.sent], list(range(len(self.sent))))
        gaps = np.diff([t for _, t in self.sent])
        self.assertAlmostEqual(gaps[4], 1 / 30 + .075)
        np.testing.assert_allclose(np.delete(gaps, 4), 1 / 30 + .001)
        sends = np.array([t for _, t in self.sent])
        np.testing.assert_allclose(self.reads[1:] - sends[:len(self.reads)-1], 1 / 30)
        self.assertLess(self.sent[-1][1], .52)
        self.assertIsNone(self.ctrl._lift_sends)

    def test_stop_during_wait_or_inference_prevents_send(self):
        def stop_in_wait(seconds):
            self.gate.latched.set()

        self.gate.latched.wait = stop_in_wait
        with self.assertRaises(home.ta.Stopped):
            self.drive(lambda i: i)
        self.assertEqual(self.sent, [(0, 0.)])
        self.gate.latched.clear()
        with self.assertRaises(home.ta.Stopped):
            self.drive(lambda _: self.gate.latched.set())
        self.assertEqual(len(self.sent), 1)

    def test_deadline_during_prediction_discards_target(self):
        self.drive(lambda _: self.elapse(2.0))
        self.assertEqual(self.sent, [])

    def test_corrected_controller_rechecks_cameras_before_dispatch_and_restores_bus(self):
        ctrl = self.ctrl
        robot = Mock()
        bus = robot.bus
        robot.configure.side_effect = lambda: self.assertIsInstance(robot.bus, home.ta.GatedConfigurationBus)
        with (
            patch.object(ctrl, "observation"),
            patch.object(ctrl, "action", return_value=[np.zeros(6)]),
            patch.object(ctrl, "camera_samples", side_effect=RuntimeError("stale frame")),
            self.assertRaisesRegex(RuntimeError, "stale frame"),
        ):
            ctrl.run_lift({"right_arm": robot}, home.ta.TASKS["lift"])
        self.assertIs(robot.bus, bus)
        robot.send_action.assert_not_called()
        robot.configure.side_effect = home.ta.Stopped()
        with self.assertRaises(home.ta.Stopped):
            ctrl.run_lift({"right_arm": robot}, home.ta.TASKS["lift"])
        self.assertIs(robot.bus, bus)
        robot.send_action.assert_not_called()
