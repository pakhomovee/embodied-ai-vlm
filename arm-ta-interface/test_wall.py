"""Hardware-free tests of Luca's physical Wall console and repair decisions."""
import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

import run
from src.so101.policy.scripted.home_vision import Seen
from src.so101.simulator.home_copy import START

ta = run.console


class RepairTest(unittest.TestCase):
    def setUp(self):
        adapter = ta.PolicyFileAdapter(run.WALL)
        adapter.reset('wall')
        self.wall = adapter.policy.wall
        self.wall.plan_fix = lambda i, z: True
        self.wall.carry_out = lambda plan: iter(())
        self.attempts = {}

    def decide(self, dx=0, angle=0, gap=None):
        w = self.wall
        w.target = [['red']] if gap is None else [['red'], ['green']]
        w.piles = []
        for i, (colour,) in enumerate(w.target):
            xy = w.slot(i)
            xy[0] += dx / 1000
            if gap is not None:
                xy[1] += (1 if i == 0 else -1) * ((gap + 29) / 1000 - w.pitch) / 2
            w.piles.append([Seen(colour, xy, np.deg2rad(angle), 1.)])
        with self.assertRaises(StopIteration) as stop:
            next(w.advance(self.attempts))
        return stop.exception.value

    def test_thresholds(self):
        for args in [dict(dx=6), dict(angle=-12), dict(gap=6), dict(dx=5.2, angle=5)]:
            self.assertTrue(self.decide(**args))
        for args in [dict(dx=6.01), dict(angle=-12.01), dict(gap=6.01)]:
            self.attempts.clear()
            self.assertIsNone(self.decide(**args))
            self.assertEqual(len(self.attempts), 1)

    def test_no_repeat(self):
        self.assertIsNone(self.decide(angle=18))
        self.assertTrue(self.decide(angle=18))
        self.assertEqual(self.wall.fixes, 1)


class WallConsoleTest(unittest.TestCase):
    def setUp(self):
        run.configure(wall=True)
        self.addCleanup(run.configure)
        args = run.parse_args(["--policy", str(run.WALL), "--port", "/dev/null"])
        self.ctl = run.HomeController(args)
        self.ctl.frames = {
            args.phone: (time.monotonic(), np.zeros((720, 1280, 3), np.uint8)),
            args.wrist: (time.monotonic(), np.zeros((480, 640, 3), np.uint8)),
        }

    def test_native_inputs_and_first_action(self):
        ctl = self.ctl
        self.assertEqual(list(ta.TASKS), ["wall"])
        self.assertEqual(ctl.initial_task, "wall")
        self.assertFalse(ctl.normalized)
        images = ctl.images("wall")
        self.assertEqual(images["front"].shape, (720, 1280, 3))
        self.assertEqual(images["wrist"].shape, (480, 640, 3))
        ctl.policy.reset("wall")
        obs = dict(images=images, state={run.SIDE: np.array(START)},
                   task=dict(name="wall", prompt=ta.TASKS["wall"].prompt))
        views = ctl.policy.module.Views(obs, ctl.policy.policy.mask)
        for key in ("phone", "wrist"):
            self.assertTrue(np.isfinite(views[key]).all())
        np.testing.assert_allclose(ctl.action(obs, 1)[0], START, atol=.2)

    def test_wall_completion_and_stop_past_deadline(self):
        ctl = self.ctl
        robot = Mock()
        ctl.open_robots = lambda sides, robots, **kw: robots.update({run.SIDE: robot})
        ctl.enable_hold = ctl.configure_gripper_limits = Mock()
        ctl.read_state = ctl.camera_samples = Mock()
        ctl.observation = Mock(return_value=dict(task=dict(name="wall")))
        ctl.send_policy_target = Mock()
        ctl.gate = Mock()
        ctl.policy = Mock()
        ctl.policy.policy.message = "built"
        for stop in (False, True):
            ctl.policy.policy.done = False
            now = [0.]

            def advance(dt):
                now[0] += 60
                if now[0] >= 240:
                    if stop:
                        ctl.gate.check.side_effect = ta.Stopped()
                    else:
                        ctl.policy.policy.done = True

            ctl.gate.latched.wait.side_effect = advance
            with patch.object(ta, "time") as clock, patch.object(ta.Controller, "action", return_value=[np.zeros(6)]):
                clock.monotonic.side_effect = lambda: now[0]
                if stop:
                    with self.assertRaises(ta.Stopped):
                        ctl.execute_operation("run", "wall")
                else:
                    self.assertIn("built", ctl.execute_operation("run", "wall"))
            self.assertEqual(now[0], 240)
        self.assertEqual(robot.bus.disconnect.call_count, 2)
