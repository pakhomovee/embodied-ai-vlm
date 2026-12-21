import json
import unittest
from unittest.mock import patch

import numpy as np

from scripts.phase4b.measure import contacts, velocity
from scripts.phase4b.track import OUT, bridge, floor_track, keys, r


class Phase4B(unittest.TestCase):
    def test_unique_event_pairs(self):
        from scripts.phase4b.intervals import pair

        a = [{"lower": 5, "upper": 7}, {"lower": 8, "upper": 9}]
        b = [{"start": 7}, {"start": 40}]
        out = pair(a, b)
        self.assertIn((a[0], b[0]), out)
        self.assertIn((a[1], None), out)
        self.assertIn((None, b[1]), out)

    def test_trial_material(self):
        from scripts.phase4b.screen import factory

        for name, expected in [("control", [0.9, 0.8]), ("low_cube", [0.63, 0.56])]:
            env = factory("sort", 8, name)
            try:
                obj = env.station.objects
                np.testing.assert_allclose(
                    [obj.primitive_static_friction, obj.primitive_dynamic_friction],
                    expected,
                )
                self.assertEqual(env.station.arm.ta.left.jaw_damping, 0.46)
            finally:
                env.close()

    def test_reference_plane_units(self):
        # The same ray should hit the same point at z = 15 mm after translating the camera.
        R = np.diag([1.0, -1.0, -1.0])
        p = np.array([100.0, 230.0, 380.0])
        K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1.0]])
        delta = np.array([2.0, -17.0, -89.0])
        cam = (
            "front",
            (p + delta)[None],
            R[None],
            500.0,
            ((p, R, K, np.zeros(5), 300), delta),
        )
        with patch.object(r, "source_pixels", return_value=np.tile([0.1, 0.2], (3, 1))):
            a = r.observation(
                cam, [(False, [500, [], [[1, 1], [2, 2], [3, 3]]])], "red"
            )
        x = r.project_centers(a, np.array([15.0]))
        np.testing.assert_allclose(x[0], p + np.array([0.1, -0.2, -1]) * 365, atol=1e-8)

    def test_tracking(self):
        n = 20
        p = np.c_[np.arange(n) + 180, np.full(n, 250.0), np.full(n, 15.0)]
        A = r.rot(np.tile([0.0, 0.0, 0.42], (n, 1)))
        sensor = (
            np.tile([260.0, 300.0, 360.0], (n, 1)),
            np.tile(np.diag([1.0, -1.0, -1.0]), (n, 1, 1)),
            570.0,
        )
        h = r.predict(p, A, sensor, 30)
        repeats = np.arange(n) == 4
        obs = (*sensor, h, np.ones_like(h, bool), np.full(n, 2000), repeats)
        arms = {"left": (np.zeros_like(p), A, np.zeros(n))}
        xyz, _, _, _, good, _ = floor_track(obs, arms, "sort")
        self.assertEqual(good.sum(), 19)
        self.assertFalse(good[4])
        self.assertLess(np.linalg.norm(xyz - p, axis=1).max(), 0.1)

    def test_evidence(self):
        q = np.full(16, 3)
        q[[0, 6, 13]] = 1
        p = np.zeros((16, 3))
        p[6] = 6
        bridge(p, np.tile(np.eye(3), (16, 1, 1)), q)
        self.assertEqual(q.tolist(), [1] + [2] * 5 + [1] + [3] * 6 + [1, 3, 3])
        np.testing.assert_allclose(p[3], 3)
        track = np.c_[p, np.tile([1, 0, 0, 0], (16, 1)), q]
        self.assertTrue(np.isnan(velocity(track)).all())

    def test_contact_interruption(self):
        pts = np.zeros((3, 22))
        pts[:, 0] = [1, 2, 4]
        pts[:, 6] = 1
        pts[:, 9:11] = [0.02, 0.03]
        impulse, x = contacts({"names": ["left/gripper_link"]}, pts, 0, "left", 6)
        self.assertEqual([a["start_tick"] for a in x], [1, 4])
        self.assertAlmostEqual(x[0]["normal_ns"], 0.04)
        self.assertAlmostEqual(x[1]["tangent_ns"], 0.03)
        self.assertEqual(impulse[3], 0)

    @unittest.skipUnless((OUT / "runs.json").exists(), "local archive")
    def test_runs(self):
        data = json.loads((OUT / "runs.json").read_text())
        self.assertEqual(len(data), 500)
        for (t, e), a, b in zip(keys(), data[::2], data[1::2], strict=True):
            self.assertEqual((a["task"], a["episode"]), (t, e))
            self.assertEqual(a["input_hash"], b["input_hash"])
            self.assertNotEqual(a["config"], b["config"])
