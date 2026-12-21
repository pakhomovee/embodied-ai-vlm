import unittest

import numpy as np

from scripts.m3t.recover import accepts, timing_shift


class TestRecoveryGate(unittest.TestCase):
    def test_wrist_regression_vetoes_overhead_improvement(self):
        before = np.array([[30.0, 2.0], [1.0, 0.5]])
        after = np.array([[0.0, 0.5], [4.0, 0.5]])
        self.assertFalse(accepts(before, after))

    def test_rejects_update_without_two_views(self):
        self.assertFalse(accepts(np.array([[30.0, 2.0]]), np.array([[0.0, 0.5]])))

    def test_accepts_improvement_with_both_views(self):
        self.assertTrue(
            accepts(
                np.array([[30.0, 2.0], [15.0, 2.0]]), np.array([[1.0, 0.5], [2.0, 0.5]])
            )
        )

    def test_timing_does_not_interpolate_unknown_or_jump(self):
        track = np.zeros((2, 10))
        track[1, 0] = 0.012
        np.testing.assert_allclose(timing_shift(track, 0, 0.4), [4.8, 0, 0])
        track[1, 7] = 3
        np.testing.assert_array_equal(timing_shift(track, 0, 0.4), 0)
        track[1, 7] = 1
        track[1, 0] = 0.2
        np.testing.assert_array_equal(timing_shift(track, 0, 0.4), 0)
