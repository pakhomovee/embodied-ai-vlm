import unittest

import numpy as np

from scripts.check_expert_robustness import disturb, rollout, scene
from so101.actuator.targets import JointTargets
from so101.actuator.trim import JointTrim
from so101.config import compose_run
from so101.expert.pickup import capture, descent


class RobustnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.targets = JointTargets(**compose_run("training").targets)

    def test_close_based_on_geometry_and_reopen_on_empty_pinch(self):
        center = [0.018, 0.003, -0.094]
        self.assertTrue(capture(center, 6.0, 46.0, 46.0))
        self.assertTrue(capture(center, 9.0, 28.0, 26.0))
        self.assertFalse(capture(center, 9.0, 46.0, 46.0))
        self.assertFalse(capture(center, 0.1, 19.0, 17.0))
        self.assertFalse(capture([0.002, 0, -0.121], 6.0, 46.0, 46.0))

    def test_descent_handles_lateral_drift_and_blocked_finger(self):
        hover, low = np.zeros(5), np.array([0.0, 20.0, 0.0, 0.0, 0.0])
        q = np.array([4.0, 12.0, 0.0, 0.0, 0.0, 46.0])
        target = descent(q, q, hover, low, [0.018, 0, -0.115])
        np.testing.assert_allclose(target, [0, 13.8, 0, 0, 0])
        self.assertIsNone(descent(q, np.r_[low, 46], hover, low, [0.002, 0, -0.121]))

    def test_trim_uses_completed_actions_and_keeps_arms_independent(self):
        trim = JointTrim(self.targets, 2)
        prev = np.tile(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 46.0], np.float32), 2)
        nominal = disturb(prev, prev, np.zeros((2, 5)), self.targets)
        issued = trim.command(nominal, prev)
        np.testing.assert_array_equal(issued, nominal)
        error = np.array([[1.0, -0.7, 0.3, 1.0, -0.5], [-1.0, 0.7, -0.3, -1.0, 0.5]])
        applied = disturb(issued, prev, error, self.targets)
        np.testing.assert_array_equal(trim.bias, np.zeros_like(error))
        trim.observe(prev, issued, applied)
        np.testing.assert_allclose(trim.bias, error, atol=3e-5)
        corrected = trim.command(nominal, applied)
        actual = disturb(corrected, applied, error, self.targets)
        np.testing.assert_allclose(actual, nominal, atol=3e-5)
        np.testing.assert_array_equal(actual[5::6], nominal[5::6])
        self.assertTrue(
            np.all(abs(corrected - applied) <= np.tile(self.targets.slew, 2) + 1e-5)
        )

    def test_slew_clipping_cannot_erase_known_bias(self):
        trim = JointTrim(self.targets, 1)
        prev = np.zeros(6, np.float32)
        trim.observe(prev, prev, np.array([2.0, -2.0, 0.0, 0.0, 0.0, 0.0]))
        clipped = self.targets.slew * [1.0, -1.0, 0.0, 0.0, 0.0, 0.0]
        trim.observe(prev, clipped, clipped)
        np.testing.assert_array_equal(trim.bias[0, :2], [2.0, -2.0])

    def test_stack_clears_support_and_sort_recovers_shared_workspace(self):
        for task, seed, bias, sigma in (
            ("stack", 2200040, 2.2, 0.55),
            ("stack", 2200068, 2.3, 0.0),
            ("sort", 2200055, 2.0, 1.0),
            ("sort", 2200075, 2.0, 0.5),
            ("sort", 2200087, 2.0, 0.5),
            ("sort", 2400083, 2.3, 0.0),
            ("sort", 2600076, 2.2, 0.55),
            ("sort", 2600097, 2.3, 0.0),
        ):
            with self.subTest(task=task, seed=seed):
                env = scene(task)
                try:
                    row = rollout(env, seed, bias, sigma, self.targets, verify=True)
                    self.assertEqual(row["reason"], "success", row)
                finally:
                    env.close()

    def test_noisy_execution_with_five_step_restarts(self):
        for task in ("lift", "stack", "sort"):
            with self.subTest(task=task):
                env = scene(task)
                try:
                    row = rollout(env, 2110000, 2.0, 0.5, self.targets, verify=True)
                    self.assertEqual(row["reason"], "success", row)
                    self.assertGreater(row["applied_rmse_deg"], 1.5)
                    np.testing.assert_allclose(
                        row["trim_deg"], row["offsets_deg"], atol=0.3
                    )
                finally:
                    env.close()


if __name__ == "__main__":
    unittest.main()
