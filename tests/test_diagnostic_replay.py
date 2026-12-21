"""Diagnostic projection and pose conventions without a graphics context."""

import unittest
from types import SimpleNamespace

import numpy as np
import sapien

from scripts.diagnostic_replay import optical_pose, schedule
from scripts.fit_diagnostic import project, solve, wrist
from scripts.reconstruct_pickups import estimate, silhouette
from scripts.render_checker import edge_width
from scripts.report_diagnostic import errors


class DiagnosticTests(unittest.TestCase):
    def test_schedule(self):
        times = schedule(43, 190)
        self.assertEqual(times[76], ("right", 2))
        self.assertEqual(times[179], ("left", 2))
        self.assertNotIn(179, schedule(43, 179))

    def test_optical_coordinates(self):
        cam = SimpleNamespace(global_pose=sapien.Pose())
        p, R = optical_pose(cam)
        np.testing.assert_allclose(p, 0)
        np.testing.assert_allclose([1, 0, 0] @ R, [0, 0, 1])
        np.testing.assert_allclose(
            project(np.array([[10.0, 0.0, 100.0]]), np.array([2, 0, 0, 0, 0, 0, 0.1])),
            [[0.088, 0]],
        )

    def test_exclusion(self):
        row = {
            "ep": 0,
            "side": "right",
            "dt": -12,
            "wrist_real": [330, 240, 9000],
            "wrist_sim": [320, 240, 9000],
            "z": 0.12,
        }
        held = dict(row, ep=3, wrist_real=[150, 270, 12000])
        closed = dict(held, ep=0, dt=2)
        self.assertEqual(
            wrist([row], "right", 1200), wrist([row, held, closed], "right", 1200)
        )
        self.assertAlmostEqual(solve(lambda x: x - 10, [1], 0.01)[0], 2)

    def test_absence(self):
        pose = sapien.Pose([0, 0, 0.015])
        self.assertIsNone(silhouette(np.zeros((480, 640, 3), np.uint8), True))
        self.assertIs(estimate(pose, None, None)[0], pose)
        r = {"wrist_sim": [1, 1, 10000], "wrist_real": [4, 5, 10000], "wrist_mae": 1}
        result = errors([(r, r), (r, dict(r, wrist_sim=[np.nan] * 3))], "wrist")
        self.assertEqual(result["paired"], 1)
        self.assertEqual(result["median"], [5, 5])

    def test_step_width(self):
        im = np.zeros((480, 640, 3), np.uint8)
        im[:, 320:] = 255
        im[:, 319:321] = [75, 75, 75]
        self.assertEqual(edge_width(im), 2)
