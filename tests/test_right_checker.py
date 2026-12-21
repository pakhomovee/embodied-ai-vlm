import json
import unittest

import numpy as np

from scripts.mount_fit.right import OUT, ROOT, mount, registered_pose


class RightChecker(unittest.TestCase):
    def setUp(self):
        self.report = json.loads(
            (ROOT / "experiments/records/right-checker.json").read_text()
        )
        self.profile = self.report["profile"]

    def test_scoped(self):
        with self.assertRaises(ValueError):
            registered_pose(np.zeros(6), self.profile)

    def test_folds(self):
        seen = []
        for row in self.report["folds"]:
            self.assertFalse(set(row["train"]) & set(row["test"]))
            seen.extend(row["test"])
        self.assertEqual(len(set(seen)), 5)
        for k in seen:
            row = self.report["captures"][k]
            self.assertLess(row["held_fold"], row["before"])

    def test_replay(self):
        file = OUT / "evidence.json"
        if not file.exists():
            self.skipTest("Original right observations missing")
        ev = json.loads(file.read_text())
        for k, s in ev["grids"].items():
            q, xyz, uv = map(np.array, s)
            p, R = registered_pose(q, self.profile)
            np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-6)
            a = mount.projection(xyz, p, R, ev["lens"]["focal_px"], ev["lens"]["k1"])
            self.assertAlmostEqual(
                np.median(np.linalg.norm(a - uv, axis=1)),
                self.report["captures"][k]["fold"],
                places=6,
            )
