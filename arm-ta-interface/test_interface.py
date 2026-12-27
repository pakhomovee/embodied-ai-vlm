"""Offline checks. No serial devices or camera processes are opened."""

import time
import tempfile
from pathlib import Path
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
from scripted_policy.vision import CORNERS, HALF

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

    def test_recording_survives_stop(self):
        self.args.record = True
        self.args.policy = run.LUCA_POLICY
        run.configure(luca=True)
        self.addCleanup(run.configure)
        ctl = run.HomeController(self.args)
        with tempfile.TemporaryDirectory() as tmp:
            from recording import Take

            def take(name, frames, ports):
                return Take(name, frames, ports, root=Path(tmp))

            def interrupted(*args):
                time.sleep(.2)
                raise ta.Stopped()

            with patch.object(run, "Take", side_effect=take), patch.object(
                ta.Controller, "execute_operation", side_effect=interrupted
            ):
                with self.assertRaises(ta.Stopped):
                    ctl.execute_operation("check", "lift")
                self.assertIsNone(ctl.take)
                for task in ("lift", "stack", "tower"):
                    ctl.frames.update(phone=(time.monotonic(), self.front),
                                      wrist=(time.monotonic(), self.wrist))
                    with self.assertRaises(ta.Stopped):
                        ctl.execute_operation("run", task)
                    clip = ctl.take
                    clip.worker.join(timeout=15)
                    self.assertFalse(clip.worker.is_alive())
                    self.assertIsNone(clip.error)
                    self.assertTrue(clip.folder.name.startswith(task + "-"))
                    for name in ("top", "wrist", "side-by-side"):
                        video = cv2.VideoCapture(str(clip.folder / (name + ".mp4")))
                        try:
                            self.assertEqual(video.get(cv2.CAP_PROP_FRAME_COUNT), clip.count)
                            self.assertTrue(video.read()[0])
                        finally:
                            video.release()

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

    def test_luca_home_actions(self):
        for task in ("lift", "stack"):
            for normalized in (False, True):
                with self.subTest(task=task, normalized=normalized):
                    adapter = ta.PolicyFileAdapter(run.LUCA_POLICY)
                    adapter.reset(task, normalized=normalized)
                    scale = np.ones(6)
                    if normalized:
                        scale = ta.normalized_scale([2697, 2382, 2197, 2334, 4095])
                        adapter.set_normalized_scales({side: scale})
                    home = np.array(ta.TASKS[task].homes[side])
                    rgb = np.full((480, 640, 3), 150, np.uint8)
                    obs = dict(images={"front": rgb, "wrist": self.wrist}, state={side: home / scale},
                               task={"prompt": ta.TASKS[task].prompt})
                    view = Real(task, "default", obs).view("front")

                    def cube(x, y, z, color):
                        points = np.rint(view.project(CORNERS + [x, y, z])).astype(np.int32)
                        cv2.fillConvexPoly(rgb, cv2.convexHull(points), color)

                    with self.assertRaisesRegex(LookupError, "red"):
                        adapter.get_action(obs)
                    cube(.245, -.09, HALF, (220, 0, 0))
                    if task == "stack":
                        cube(.235, 0, HALF, (0, 200, 0))
                    # Ideal follower with a 16% jaw reading on a gripped cube.
                    closed = released = False
                    for _ in range(240):
                        command = adapter.get_action(obs)
                        delta = abs((command - obs["state"][side]) * scale)
                        self.assertLessEqual(max(delta[:5]), 4.01)
                        if command[5] < 16:
                            closed = True
                            command[5] = 16
                        if task == "stack" and closed and command[5] > 20 and not released:
                            released = True
                            rgb[:] = 150
                            cube(.235, 0, 3 * HALF, (220, 0, 0))
                        obs["state"][side] = command
                    self.assertTrue(closed)
                    self.assertEqual(released, task == "stack")
                    expert = adapter.policy.expert
                    self.assertIn("grasp red attempt 1", expert.log)
                    if task == "lift":
                        self.assertGreater(expert.centre()[2], .065)
                    else:
                        np.testing.assert_allclose((command * scale)[:5], home[:5], atol=.01)
                    obs["state"][side][0] += 15
                    with self.assertRaisesRegex(RuntimeError, "tracking error"):
                        adapter.get_action(obs)

    def test_luca_far_lift_keeps_wrist_inside_limits(self):
        adapter = ta.PolicyFileAdapter(run.LUCA_POLICY)
        adapter.reset("lift")
        from src.so101.policy.scripted.expert import LiftExpert, LIFT_CENTRE_M

        # Commanded grasp just before the failed 25 mm vertical lift.
        grasp = np.array([-5.38308, 41.62273, -26.82265, 83.83561, -1.36703, .005])
        expert = LiftExpert()
        expert.reset(adapter.module.HomeWorld("lift", {"state": {side: grasp}}))
        expert._start()
        expert.yaw = 3.110878
        start = expert.centre()
        path = list(expert.raise_held(LIFT_CENTRE_M))
        first = expert.kin.grasp_center(path[8][:5])
        np.testing.assert_allclose(first - start, [-.005, 0, .025], atol=.0001)
        self.assertLess(max(q[3] for q in path), expert.kin.limits[3, 1])
        self.assertGreater(expert.centre()[2], .08)

    def test_luca_diagonal_stack(self):
        adapter = ta.PolicyFileAdapter(run.LUCA_POLICY)
        adapter.reset("stack")
        from src.so101.policy.scripted.expert import StackExpert, Unreachable

        # Replay the 22:19 grasp with the measured jaw opening.
        q = np.array([-9.46996, 42.89201, -28.98621, 84.73483, -3.13341, 12.96])
        world = adapter.module.HomeWorld("stack", {"state": {side: q}})
        expert = StackExpert()
        expert.reset(world)
        expert._start()
        expert.yaw = -3.131807
        expert.grip = .005
        with self.assertRaises(Unreachable):
            next(expert.transfer([.299, .01], .0705, .0585))
        with self.assertRaises(Unreachable):
            next(expert.transfer([.339, -.078], .0705, .0585))
        path = np.array(list(expert.transfer([.299, -.062], .0705, .0585)))
        xyz = np.array([expert.kin.grasp_center(row[:5]) for row in path])
        np.testing.assert_allclose(xyz[-1], [.299, -.062, .064], atol=.0001)
        self.assertTrue(np.all(xyz[xyz[:, 2] < .0585, 1] > .014))
        self.assertLess(path[:, 3].max(), expert.kin.limits[3, 1])
        self.assertTrue(np.all(abs(np.diff(path[:, :5], axis=0)) <= expert.adapter.slew[:5] + .001))

    def test_luca_requires_home_calibration(self):
        adapter = ta.PolicyFileAdapter(run.LUCA_POLICY)
        with self.assertRaisesRegex(ValueError, "right follower"):
            adapter.reset("sort")
        adapter.reset("lift", normalized=True)
        with self.assertRaisesRegex(ValueError, "calibration scales"):
            adapter.get_action(dict(images={}, state={side: np.zeros(6)},
                                    task={"prompt": ta.TASKS["lift"].prompt}))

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
