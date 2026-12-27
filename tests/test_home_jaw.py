"""Independent measurements of the moving jaw from the pilot wrist video."""

import importlib.util
import unittest

import numpy as np

from scripts.home_copy_jaw import (
    Sample,
    groups,
    interpolation_check,
    locate,
    score,
    seeds,
    unloaded,
)


class TestHomeJaw(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("scipy"), "requires scipy")
    def test_fit_on_a_brightness_gradient(self):
        y, x = np.mgrid[:70, :80]
        b = y - 35.7
        a = x - 33.2 - 0.22 * b
        image = (
            171 + 0.12 * x - 0.09 * y - 17 * np.exp(-((a / 3) ** 2 + (b / 4) ** 2) / 2)
        )
        np.testing.assert_allclose(locate(image, [35, 38]), [33.2, 35.7], atol=1e-3)
        self.assertIsNone(locate(image, [77, 66]))
        self.assertIsNone(locate(np.full(image.shape, 120), [35, 38]))

    def test_select_only_steady_windows_and_exclude_initial_closure(self):
        t = np.arange(301) / 30
        q = np.full_like(t, 21)
        q[(t <= 2) | ((t >= 4) & (t <= 7))] = 16
        measured = np.column_stack((t, q))
        (free, hold) = groups(t, measured, False)
        self.assertEqual(free[0:2], (False, 21))
        self.assertEqual(hold[0:2], (True, 16))
        self.assertTrue(np.all((t[hold[2]] > 4.25) & (t[hold[2]] < 6.75)))
        self.assertTrue(np.all(t[free[2]] > 2.3))
        self.assertFalse(any(h for h, _, _ in groups(t, measured, True)))

    @staticmethod
    def reference():
        samples = [Sample(q, False, np.arange(30), seeds(q)) for q in (9, 13, 18, 23)]
        samples.append(Sample(17, True, np.arange(200), seeds(17) + 40))
        return samples

    def test_interpolate_only_unloaded_angles(self):
        samples = self.reference()
        predict = unloaded(samples)
        np.testing.assert_allclose(predict(17), seeds(17))
        np.testing.assert_allclose(predict([10, 20]), [seeds(10), seeds(20)])
        with self.assertRaises(ValueError):
            predict(24)
        with self.assertRaises(ValueError):
            unloaded(samples[1:])

    def test_omitted_angle_is_never_used_for_calibration(self):
        samples = self.reference()
        with self.assertRaises(ValueError):
            interpolation_check(samples)
        extra = Sample(14, False, np.arange(15), seeds(14) + [3, -4])
        checks = interpolation_check([*samples, extra, extra])
        self.assertEqual([r["jaw_percent"] for r in checks], [13, 14, 18])
        np.testing.assert_allclose(checks[1]["error_px"], [5, 5])

    def test_motor_and_deflection_errors_are_separated(self):
        predict = unloaded(self.reference())
        shift = np.array([[2.0, 1.0], [3.0, -1.0]])
        s = Sample(16, True, np.array([0.0334, 0.0666]), seeds(16) + shift)
        estimates = {8: (15.0, shift), 16: (15.0, shift)}
        result = score([s], predict, estimates)
        self.assertAlmostEqual(result["deflection_error_px"], 0)
        self.assertGreater(result["total_error_px"], 5)
        self.assertGreater(result["zero_deflection_error_px"], 2)

    def test_average_weights_plateaus_by_duration(self):
        predict = unloaded(self.reference())
        a = Sample(16, True, np.array([0]), seeds(16) + [4, 0])
        b = Sample(17, True, np.array([1, 2, 3]), seeds(17))
        poses = {i * 240: (17 if i else 16, np.zeros((2, 2))) for i in range(4)}
        result = score([a, b], predict, poses)
        self.assertEqual(result["frames"], 4)
        self.assertAlmostEqual(result["deflection_error_px"], 1)
        self.assertAlmostEqual(result["total_error_px"], 1)


if __name__ == "__main__":
    unittest.main()
