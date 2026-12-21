import unittest

import numpy as np

from scripts.geometry_fit import fk
from scripts.independent.clearance import clearance
from scripts.independent.mechanics import LIMIT, fit, transform
from scripts.independent.periods import compare, matched


class IndependentGeometry(unittest.TestCase):
    def test_surface_distance(self):
        a = np.array([[[0.0, 0.0, 0.0], [5, 0, 0], [0, 5, 0]]])
        b = np.array([[[1.0, 1.0, -1.0], [1, 1, 1], [1, 2, 1]]])
        self.assertEqual(clearance(a, b), 0)
        self.assertAlmostEqual(clearance(a, b + [0, 0, 3]), 2)
        self.assertAlmostEqual(clearance(a, a + [0, 0, 0.2]), 0.2)
        self.assertAlmostEqual(clearance(a, a + [6, 0, 0]), 1)

    def test_zero_perturbation(self):
        q = np.random.default_rng(42).normal(size=(20, 6)) * 35
        cal = {"root_delta_world_mm": [2, 1, -1], "joint_delta_deg": [1, 2, -1, 0, 2]}
        for side in ["left", "right"]:
            p, R = transform(q, q, side, cal, LIMIT * 0)
            a, b = fk(q, side, cal)
            np.testing.assert_allclose(p, a, atol=1e-8)
            np.testing.assert_allclose(R, b, atol=1e-8)

    def test_robust_fit(self):
        rng = np.random.default_rng(1)
        J = rng.normal(size=(500, 3)) * 10
        x = np.array([0.5, -0.4, 0.15])
        y = -J @ x
        y[::30] += 60
        np.testing.assert_allclose(fit(J, y, np.arange(500) // 5), x, atol=0.02)

    def test_periods(self):
        e = np.arange(100)
        a = np.c_[e, e >= 49, e * 0, np.zeros((100, 6))]
        self.assertEqual(compare(a)["break_episode"], 49)
        self.assertEqual(len(matched(a, 2)["pairs"]), 49)
        a[49:, 3] = 4
        self.assertFalse(matched(a, 2)["pairs"])
