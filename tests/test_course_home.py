"""Local checks of the course integration. No physical devices or network."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np
import torch
from test_align_iphone import projected_scene

from scripts import check_course_home as home
from scripts import mt01_course_policy as mt
from scripts.phone_reseat import FixedTape, fit


class Table(unittest.TestCase):
    def test_returned_phone(self):
        image = projected_scene()
        grid = home.phone.plane_map(0)
        for angle, dx, dy, zoom in ((0, 0, 0, 1), (3, 12, 17, 1.02), (-5, -28, -35, 1), (0, 0, 55, 1)):
            m = cv.getRotationMatrix2D((639.5, 359.5), angle, zoom)
            m[:, 2] += [dx, dy]
            frame = cv.warpAffine(image, m, (1280, 720), borderValue=(80, 80, 80))
            reg = FixedTape()
            reg.update(frame, 0)
            self.assertFalse(reg.valid)
            reg.update(frame, 0.6)
            self.assertTrue(reg.valid)
            np.testing.assert_allclose(cv.transform(grid, reg.matrix), cv.transform(grid, m), atol=1.5)
            offsets = home.tape_offsets(home.phone.dark_mask(reg.warp(frame, grid)))
            self.assertTrue(home.matches_tape(offsets))
            reg.update(np.zeros_like(frame), 0.7)
            self.assertFalse(reg.valid)

    def test_ambiguous_frames(self):
        for frame in (projected_scene(strips={}), projected_scene()[:, ::-1], projected_scene()[:480]):
            with self.assertRaises(ValueError):
                fit(frame)
        live = {"A": (0, 1), "B": (0, 1), "C": (-.5, 12), "D": (0, 1)}
        self.assertTrue(home.matches_tape(live))
        self.assertFalse(home.matches_tape({**live, "D": (0, 11)}))
        self.assertFalse(home.matches_tape({**live, "C": (6, 12)}))
        self.assertFalse(home.matches_tape({"A": (0, 1), "B": (0, 1)}))
        self.assertFalse(home.matches_tape({"A": (0, 1), "B": (0, 1), "D": (6, 6)}))

    def test_stale_frames_fail(self):
        grid = np.zeros((480, 640, 2), np.float32)
        with patch.object(home.LENS.__class__, "read_text", return_value="{}"):
            stale = SimpleNamespace(latest=(0.1, None))
            cameras = home.Cameras(stale, stale, FixedTape(), grid)
            with self.assertRaisesRegex(RuntimeError, "fresh"):
                cameras.pair(timeout=0.01)


class Policy(unittest.TestCase):
    def setUp(self):
        self.policy = mt.DummyPolicy.__new__(mt.DummyPolicy)
        self.policy.stride = 5
        self.policy.tasks = ["lift", "stack"]
        self.policy.bounds = [np.full(6, -100), np.full(6, 100), np.array([3, 4, 4, 3, 3, 10])]
        self.pred = torch.zeros(1, 30, 1, 6)
        self.pred[..., 2] = 50
        self.pred[..., 5] = -4
        self.policy.model = Mock(return_value=(self.pred,))
        self.policy.grip = Mock()
        self.policy.grip.target.side_effect = lambda old, new, **kwargs: min(old + 10, 46)
        self.policy.reset()
        self.q = np.array([0, 0, 0, 0, 0, 23.0])
        self.observation = {
            "images": {
                "front": np.full((480, 640, 3), 9, np.uint8),
                "wrist": np.zeros((480, 640, 3), np.uint8),
            },
            "state": {"right_arm": self.q},
            "prompt": "lift the cube",
        }

    def test_history_stride_and_jaw_feedback(self):
        for tick in range(6):
            self.q[5] = 23 + tick
            result = self.policy.get_action(self.observation)
            self.assertEqual(result.shape, (6,))
            self.assertEqual(result[2], 4 * (tick + 1))
            self.assertEqual(result[5], min(33 + 10 * tick, 46))
            self.assertEqual(self.policy.grip.target.call_args.args[1], self.q[5])
            self.assertFalse(self.policy.grip.target.call_args.kwargs["close"])
        self.assertEqual(self.policy.model.call_count, 2)
        rgb, states, task = self.policy.model.call_args.args
        self.assertEqual(tuple(rgb.shape), (1, 4, 2, 144, 192, 3))
        self.assertEqual(rgb[0, 0, :, 0, 0, 0].tolist(), [9, 0])
        self.assertEqual(states[0, :, 0, 5].tolist(), [23, 23, 23, 28])
        self.assertEqual(task.item(), 0)
        self.policy.reset()
        self.assertEqual(self.policy.get_action(self.observation)[2], 4)

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "--no-normalized"):
            self.policy.enable_normalized()
        with self.assertRaises(ValueError):
            mt.DummyPolicy(mt.DummyPolicyConfig("dual_arm"))
        with self.assertRaises(ValueError):
            self.policy.get_action(dict(self.observation, prompt="sort the cubes by color"))
        self.pred[0, 0, 0, 0] = torch.nan
        with self.assertRaises(ValueError):
            self.policy.get_action(self.observation)


class Console(unittest.TestCase):
    def test_inactive_goal_is_not_a_command(self):
        calibration = {j: SimpleNamespace(range_min=0, range_max=4095) for j in home.JOINTS}
        calibration["elbow_flex"] = SimpleNamespace(range_min=772, range_max=2969)
        readings = np.array([2058, 886, 2966, 2772, 2092, 2361])
        with patch("builtins.print") as output:
            home.report_positions(readings, np.zeros(6, dtype=int), calibration)
        log = str(output.call_args_list)
        self.assertIn("All goal registers read zero", log)
        self.assertIn("Goals outside calibration", log)
        self.assertNotIn("-260.75", log)
        self.assertNotIn("Elbow register minus", log)
        readings[2] = 2970
        with patch("builtins.print"), self.assertRaisesRegex(RuntimeError, "elbow_flex outside"):
            home.report_positions(readings, readings, calibration)

    def test_motion_operations_rejected_before_hardware(self):
        controller = home.LiftCheck(None, None)
        for op in ("home", "reset", "run", "release"):
            with self.assertRaises(ValueError):
                controller.execute(op, "lift")

    def test_course_check(self):
        frame = np.full((480, 640, 3), [1, 2, 3], np.uint8)
        feeds = Mock()
        feeds.pair.return_value = {"front": (0, frame), "wrist": (0, frame)}
        controller = home.LiftCheck(feeds, "unused")
        motors = Mock()
        motors.bus.calibration = {j: SimpleNamespace(range_min=0, range_max=4095) for j in home.JOINTS}
        motors.bus.sync_read.side_effect = lambda field, **kw: dict.fromkeys(
            home.JOINTS, 0 if field == "Torque_Enable" else 2000
        )
        pose = (8.16, -89.46, 88.48, 71.62, 7.98, 22.41)
        motors.get_observation.return_value = {f"{j}.pos": v for j, v in zip(home.JOINTS, pose)}

        def open_robots(sides, robots, *, normalized):
            self.assertFalse(normalized)
            robots.update(right_arm=motors)

        controller.open_robots = open_robots
        controller.policy = Mock()

        def action(obs, *, on_raw, strict):
            np.testing.assert_array_equal(obs["images"]["front"][0, 0], [3, 2, 1])
            on_raw(np.array(pose))
            return np.array(pose)

        controller.policy.get_action.side_effect = action
        with patch("builtins.print"):
            controller.execute("check", "lift")
            motors.get_observation.return_value["shoulder_lift.pos"] = -31.56
            with self.assertRaisesRegex(RuntimeError, "Starting pose mismatch") as ctx:
                controller.execute("check", "lift")
            self.assertNotIn("Reset", str(ctx.exception))
            motors.bus.calibration["elbow_flex"].range_max = 2003
            with self.assertRaisesRegex(RuntimeError, "3 ticks from a limit"):
                controller.execute("check", "lift")
        controller.policy.get_action.assert_called_once()
        controller.policy.reset.assert_called_with(task_name="lift", normalized=False)
        motors.bus.disconnect.assert_called_with(disable_torque=False)
        motors.send_action.assert_not_called()
        motors.configure.assert_not_called()
        motors.bus.enable_torque.assert_not_called()
