"""Hardware-free regressions for follower commands and failure handling."""
import unittest

import numpy as np

from so101.policy.scripted.home_follower import station_policy
from so101.policy.scripted.home_robust import StopMotion
from so101.simulator.home_copy import START


class FollowerTests(unittest.TestCase):
    def setUp(self):
        self.p = station_policy()
        self.state = np.array(START, float)
        self.p.act({"state": self.state})

    def close(self, width):
        self.p.jaw = self.state[5] = 32.
        commands = [32.]
        for _ in self.p.soft_close():
            commands.append(self.p.jaw)
            self.state[5] = max(width, self.p.jaw)
        self.assertLessEqual(max(-np.diff(commands)), 2.)
        self.assertGreater(min(commands), 0.)
        return commands[-1]

    def test_light_grip(self):
        self.assertEqual(self.close(16.), 12.)
        self.assertTrue(self.p.holding())

    def test_empty_grip(self):
        self.close(0.)
        self.assertFalse(self.p.holding())

    def test_slip_interrupts_transfer(self):
        from so101.policy.scripted.home_robust import LostGrip
        self.p.q = self.state[:5].copy()
        self.state[5] = self.p.jaw = 9.
        with self.assertRaises(LostGrip):
            list(self.p.transfer({"carry": [self.p.q] * 4}))

    def test_stale_image_rejected(self):
        self.p.obs.update(t=10., wrist_t=9., wrist=np.zeros((480, 640, 3), np.uint8))
        with self.assertRaisesRegex(StopMotion, "stale"):
            list(self.p.frame("wrist"))

    def test_failure_latches(self):
        with self.assertRaisesRegex(StopMotion, "invalid follower"):
            self.p.act({"state": np.full(6, np.nan)})
        with self.assertRaisesRegex(StopMotion, "invalid follower"):
            self.p.act({"state": self.state})

    def test_stall_latches_with_bounded_lead(self):
        previous = self.state
        with self.assertRaisesRegex(StopMotion, "stalled"):
            for _ in range(100):
                cmd = self.p.act({"state": self.state})
                self.assertLessEqual(max(abs(cmd[:5] - self.state[:5])), 7.901)
                self.assertLessEqual(max(abs(cmd[:5] - previous[:5])), 1.501)
                previous = cmd

    def test_far_pick_requires_clear_inward_lift(self):
        from so101.policy.scripted.home_vision import CUBE, SPOT, Seen
        cube = Seen("red", np.array([.310, .120]), 0., 1.)
        self.p.report = {"columns": [["red", "blue", "green"]]}
        self.p.loose = [cube]
        plan = self.p.plan_place(cube, SPOT, CUBE / 2, 0)
        self.assertIsNotNone(plan)
        first = self.p.kin.grasp_center(plan["first"])
        self.assertLess(self.p.radius(first[:2]), self.p.radius(cube.xy) - .025)
        for q in plan["down"] + plan["carry"]:
            self.assertTrue(np.all((q >= self.p.low) & (q <= self.p.high)))
        self.p.loose.append(Seen("green", np.array([.246, .089]), 0., 1.))
        self.assertIsNone(self.p.plan_place(cube, SPOT, CUBE / 2, 0))
