"""Offline checks. No serial devices or camera processes are opened."""

import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
import run
import cv2
import numpy as np
from scripted_policy.real import Real
from scripted_policy import tasks
from scripted_policy.grasp import PickupController
from scripted_policy.tasks import locate

ta = run.console
side = run.SIDE


class InterfaceTest(unittest.TestCase):
    def setUp(self):
        run.configure()
        self.args = SimpleNamespace(
            phone="phone",
            wrist="wrist",
            port="/dev/null",
            id="home_right",
            policy=run.POLICY,
            degrees=False,
        )
        self.front = np.full((720, 1280, 3), 170, np.uint8)
        self.wrist = np.full((480, 640, 3), 130, np.uint8)

    def test_commands(self):
        for task in ("lift", "stack"):
            for degrees in (False, True):
                with self.subTest(task=task, degrees=degrees):
                    self.args.degrees = degrees
                    ctl = run.HomeController(self.args)
                    robot = Mock(is_calibrated=True)
                    robot.calibration = {
                        j: SimpleNamespace(range_min=0, range_max=n)
                        for j, n in zip(ta.JOINTS, [2697, 2382, 2197, 2334, 4095, 1343])
                    }
                    robot.bus.sync_read.return_value = dict.fromkeys(ta.JOINTS, 0)
                    robot.bus.read.return_value = ta.GRIPPER_MAX_TORQUE
                    robot.send_action.side_effect = lambda values: values
                    home = np.array(ta.TASKS[task].homes[side])

                    def observation():
                        return dict(
                            zip([j + ".pos" for j in ta.JOINTS], home / ctl.scales.get(side, 1))
                        )

                    robot.get_observation.side_effect = observation

                    def lift(observe, act, send, *args, **kwargs):
                        send(act(observe()))

                    with (
                        patch("lerobot.robots.make_robot_from_config", return_value=robot) as make,
                        patch.object(ta, "run_lift", lift),
                        patch.object(ta, "TASK_RUN_SECONDS", 0),
                    ):
                        for operation in ("check", "run"):
                            ctl.frames = {
                                "phone": (time.monotonic(), self.front),
                                "wrist": (time.monotonic(), self.wrist),
                            }
                            ctl.execute_operation(operation, task)
                            if operation == "check":
                                robot.send_action.assert_not_called()
                        self.assertEqual(make.call_args.args[0].use_degrees, degrees)
                        sent = robot.send_action.call_args.args[0]
                        self.assertEqual(list(sent), list(observation()))
                        np.testing.assert_allclose(
                            list(sent.values()), list(observation().values()), atol=0.2
                        )
                        self.assertIsNone(ctl.simulation)

    def test_home_routes(self):
        # Last measured state and wrist XY from the failed Lift. Yaw approximated
        # from the overhead observation because the wrist log only stores XY.
        scale = ta.normalized_scale([2697, 2382, 2197, 2334, 4095])
        state = np.array([-19.0211, -32.3258, 45.9263, 57.4122, 12.4298, 22.6359]) * scale
        observation = dict(images={"front": self.wrist.copy()}, state={side: state})
        track = tasks.PickupTrack("red", "red", np.array([0.3264, 0.065, 0.014]))
        arm = PickupController(Real("lift", "default", observation), "right")
        source = arm.target_in_base(track.estimate)
        with (
            patch.object(tasks, "lock", return_value=("unsafe", source)),
            patch.object(tasks, "pick") as pick,
            patch.object(tasks, "staging_plan", side_effect=AssertionError),
        ):
            tasks.transfer(arm, track, "auto")
            pick.assert_called_once()
            plan = pick.call_args.args[1]
            self.assertEqual(plan.tilt, 45)
            self.assertTrue(plan.lift)

        # Empty staging area and a green base at the home copy position.
        arm = PickupController(Real("stack", "default", observation), "right")
        _, path, staged = tasks.staging_plan(
            arm, track, arm.target_in_base(track.estimate), np.array([0.235, 0]), 0.029
        )
        self.assertTrue(path)
        low, high = arm.io.geometry["zones"]["right"]
        self.assertTrue(np.all((low <= staged[:2]) & (staged[:2] <= high)))

    def test_projection(self):
        ctl = run.HomeController(self.args)
        # Current 1280x720 phone view, measured cube silhouette near the right tape.
        self.front[460:493, 635:663] = (0, 0, 220)
        ctl.frames = {
            "phone": (time.monotonic(), self.front),
            "wrist": (time.monotonic(), self.wrist),
        }
        images = ctl.images("lift")
        io = Real("lift", "default", dict(images=images, state={side: np.zeros(6)}))
        self.assertEqual(io.view("right").rgb.shape, (480, 640, 3))
        self.assertEqual(io.view("front").rgb.shape, (480, 640, 3))
        track = locate(io, "red", "right")
        np.testing.assert_allclose(track.estimate[:2], [0.333, -0.126], atol=0.005)


if __name__ == "__main__":
    unittest.main()
