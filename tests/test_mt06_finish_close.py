"""Offline checks for the experimental Lift jaw ramp."""
import unittest
from unittest.mock import patch

import numpy as np

from scripts import mt06_course_policy as mt06


class FinishCloseTests(unittest.TestCase):
    def setUp(self):
        self.policy = mt06.DummyPolicy(mt06.DummyPolicyConfig())
        self.policy.finish_close = True
        self.q = np.array([8., -92., 85., 67., 8., 46.])
        image = np.zeros((480, 640, 3), dtype=np.uint8)
        self.obs = dict(state={"right_arm": self.q}, images=dict(front=image, wrist=image),
                        prompt="lift the cube")

    def actions(self, count):
        def plan(task, q, frames):
            chunk = np.tile(q, (5, 1))
            chunk[:, 5] = -1
            if self.policy.step == 0:
                chunk[4, 5] = 1
            return chunk

        with patch.object(self.policy, "_plan", plan):
            return [self.policy.get_action(self.obs)[5] for _ in range(count)]

    def test_single_pulse_crosses_chunks_then_releases_even_if_feedback_stays_open(self):
        self.assertEqual(self.actions(14), [46]*4 + [43, 40, 37, 34, 31, 28, 25, 17, 27, 37])

    def test_reset_clears_ramp(self):
        self.actions(6)
        self.policy.reset()
        self.assertEqual(self.actions(1), [46])

    def test_baseline_and_stack_do_not_override_open(self):
        self.policy.finish_close = False
        self.assertEqual(self.actions(6), [46]*4 + [43, 46])
        self.policy.finish_close = True
        self.policy.reset()
        self.policy.task = "stack"
        self.assertTrue(self.policy.close_request(True, 46))
        self.assertFalse(self.policy.close_request(False, 43))

    def test_partial_ramp_and_existing_pressure_regulation(self):
        self.policy.task = "lift"
        self.assertTrue(self.policy.close_request(True, 28))
        self.assertTrue(self.policy.close_request(False, 25))
        self.assertFalse(self.policy.close_request(False, 17))
        self.assertTrue(self.policy.close_request(True, 23))
        self.assertFalse(self.policy.close_request(False, 23))
