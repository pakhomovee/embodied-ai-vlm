"""Independent synthetic checks isolate the scorer from the controller and SAPIEN."""

import copy
import unittest
from math import cos, radians, sin
from types import SimpleNamespace

import numpy as np

from scoring import HORIZON, Block, Evidence, Gate, Score


class Cube:
    quiet = Block.quiet

    def __init__(self):
        self.pose = SimpleNamespace(p=np.zeros(3), q=np.array([1.0, 0.0, 0.0, 0.0]))
        self.body = SimpleNamespace(linear_velocity=np.zeros(3), angular_velocity=np.zeros(3))
        self.height = 0.05

    def low(self):
        return self.height


class Checks(unittest.TestCase):
    def setUp(self):
        self.red = Cube()
        self.green = Cube()
        self.tower = Evidence(on_green=True, green_table=True)
        self.grip = Evidence(grip=True, fixed=0.01, moving=0.01, red_clear=False)

    def test_elapsed_with_deadline_and_takeover(self):
        s = Score()
        s.ticks = HORIZON - 721
        for i in range(720):
            s.step(self.grip, self.red, None)
            if i == 412:
                s = copy.deepcopy(s)
        self.assertEqual(s.dwell, 719)
        self.assertFalse(s.done)
        s.step(self.grip, self.red, None)
        self.assertTrue(s.won)
        self.assertEqual(s.ticks, HORIZON)
        self.assertEqual(s.dwell, 720)

    def test_every_start_and_thresholds(self):
        for shift, angle, accept in (
            (2.9999, 2.9999, True),
            (3.0001, 0, False),
            (0, 3.0001, False),
        ):
            self.setUp()
            s = Score()
            s.step(self.grip, self.red, None)
            self.red.pose.p[0] = 0.0015
            s.step(self.grip, self.red, None)
            self.red.pose.p[0] = shift / 1000.0
            self.red.pose.q = -np.array(
                [cos(radians(angle / 2)), 0.0, 0.0, sin(radians(angle / 2))]
            )
            s.step(self.grip, self.red, None)
            self.assertEqual(s.dwell, 2 if accept else int(shift > 3))
        self.setUp()
        s = Score()
        for _ in range(12):
            s.step(self.grip, self.red, None)
        self.red.pose.p[0] = 0.002
        s.step(self.grip, self.red, None)
        self.red.pose.p[0] = 0.0031
        s.step(self.grip, self.red, None)
        self.assertEqual(s.dwell, 1)
        self.assertEqual(s.first_lift, 1)

    def test_lift_loss(self):
        s = Score()
        for _ in range(35):
            s.step(self.grip, self.red, None)
        s.step(Evidence(fixed=0.1), self.red, None)
        self.assertEqual(s.n, 0)
        self.red.height = 0.0500001
        s.step(self.grip, self.red, None)
        self.assertEqual(s.n, 1)
        self.red.height = 0.0499999
        s.step(self.grip, self.red, None)
        self.assertEqual(s.n, 0)

    def test_stack_threshold_equality(self):
        self.red.body.linear_velocity[1] = 0.01
        self.red.body.angular_velocity[2] = 0.2
        self.assertTrue(self.red.quiet())
        self.red.body.angular_velocity[2] = np.nextafter(0.2, np.inf)
        self.assertFalse(self.red.quiet())

    def test_stack_rejects_and_takeover(self):
        s = Score()
        for _ in range(125):
            s.step(self.tower, self.red, self.green)
        self.assertEqual(s.dwell, 0)
        s.step(self.grip, self.red, self.green)
        for key in ("red_clear", "green_clear", "on_green", "green_table"):
            e = copy.copy(self.tower)
            setattr(e, key, False)
            s.step(self.tower, self.red, self.green)
            s.step(e, self.red, self.green)
            self.assertEqual(s.dwell, 0)
        for cube in (self.red, self.green):
            for v, limit in ((cube.body.linear_velocity, 0.01), (cube.body.angular_velocity, 0.2)):
                v[0] = limit - 1e-7
                s.step(self.tower, self.red, self.green)
                self.assertEqual(s.dwell, 1)
                v[0] = limit + 1e-7
                s.step(self.tower, self.red, self.green)
                self.assertEqual(s.dwell, 0)
                v[0] = 0.0
        s.ticks = HORIZON - 120
        for i in range(119):
            s.step(self.tower, self.red, self.green)
            if i == 60:
                s = copy.deepcopy(s)
        self.assertFalse(s.done)
        s.step(self.tower, self.red, self.green)
        self.assertTrue(s.won)
        self.assertEqual(s.ticks, HORIZON)
        self.assertEqual(s.dwell, 120)

    def test_motor_gate_chatter_release_regrasp(self):
        g = Gate()
        tick = 0
        for n, e, suppressed in [
            (20, Evidence(), False),
            (7, self.grip, False),
            (1, Evidence(), False),
            (7, self.grip, False),
            (1, self.grip, True),
            (7, Evidence(), True),
            (1, Evidence(), False),
            (8, self.grip, True),
            (20, self.tower, True),
            (1, Evidence(), False),
        ]:
            for _ in range(n):
                tick += 1
                g.step(e, tick)
            self.assertEqual(g.suppressed, suppressed)
        self.assertEqual(len(g.events), 4)


if __name__ == "__main__":
    unittest.main()
