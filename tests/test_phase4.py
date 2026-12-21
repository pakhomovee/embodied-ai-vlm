"""Small deterministic tests. Archive checks activate when the offline run is available."""

import json
import unittest
from collections import Counter

import numpy as np

from scripts.phase4.benchmark import LABEL, OUT, db, spans, split, wrist_motion
from scripts.phase4.physics import jobs
from scripts.phase4.reconstruct import SYM, angle, matrix, quat, rot
from scripts.phase4.synthetic import exercise
from scripts.phase4.validate import synthetic


class Phase4Tests(unittest.TestCase):
    def test_symmetric_rotations(self):
        self.assertEqual(len(SYM), 24)
        np.testing.assert_allclose(angle(SYM), 0, atol=1e-6)
        R = rot(np.array([[0.15, -0.31, 0.1], [0.0, 0.0, np.pi / 2]]))
        np.testing.assert_allclose(matrix(quat(R)), R, atol=1e-6)
        self.assertAlmostEqual(float(angle(rot(np.array([0.0, 0.0, 0.33])))), 0.33)

    def test_persistence(self):
        self.assertEqual(spans([1, 1, 1, 0, 1, 1, 0, 1, 1, 1]), [(0, 2), (7, 9)])

    def test_duplicate_wrist_evidence(self):
        feature = [9000, None, [[100, 100], [200, 100], [200, 200], [100, 200]]]
        jaw = np.r_[45.0, np.full(11, 31.0)]
        grip = np.zeros((12, 8))
        grip[:, 3] = 1
        grip[:, 0] = np.arange(12) * 0.004
        self.assertFalse(
            wrist_motion(
                [[i > 1, feature, None] for i in range(12)], jaw, grip, "right", "red"
            )
        )
        self.assertTrue(
            wrist_motion([[False, feature, None]] * 12, jaw, grip, "right", "red")
        )

    def test_frozen_split(self):
        self.assertEqual(
            Counter(split(e) for t, e in LABEL),
            {"development": 150, "validation": 50, "reserved": 50},
        )
        self.assertEqual(LABEL["stack", 63]["right_object"], "green")
        self.assertEqual(sum(int(v["pre_intervention"]) for v in LABEL.values()), 5)
        for k, n in [("robust", 1090), ("nominal", 500), ("action", 250)]:
            self.assertEqual(len(set(jobs(k))), n)

    def test_synthetic_support(self):
        self.assertLess(synthetic()["planar_mm"][1], 3)
        curves = exercise()
        for v in curves.values():
            self.assertLess(v["position_mm"][0], 1)
            self.assertLess(v["position_mm"][1], 3)
        self.assertEqual(curves["occlusion"]["occluded_grades"], [2] * 5 + [3] * 10)

    @unittest.skipUnless((OUT / "report.json").exists(), "needs completed offline run")
    def test_archive(self):
        def query(q):
            return db.sql(q.replace("@", OUT.as_posix())).fetchall()

        self.assertEqual(
            query(
                "select count(*),count(distinct (task_id,episode,role_id)),count(distinct (task_id,episode,frame)) from '@/real_trajectories.parquet'"
            ),
            [(125752, 450, 67343)],
        )
        self.assertEqual(
            query("select count(*) from '@/simulation_ticks.parquet'"), [(2005732,)]
        )
        self.assertEqual(query("select count(*) from '@/outcomes.parquet'"), [(750,)])
        self.assertEqual(
            query(
                "select count(*) from '@/perturbations.parquet' where variant='repeat' and (changed or peak_mm>0.001)"
            ),
            [(0,)],
        )
        self.assertEqual(
            query(
                "select count(*) from '@/interaction_events.parquet' where lower>upper or start>\"end\""
            ),
            [(0,)],
        )
        self.assertEqual(len(list((OUT / "frames").glob("*.json"))), 250)
        for task, e in LABEL:
            key = f"{task}-{e}"
            series = (OUT / "series" / f"{key}.js").read_text()
            self.assertIn("window.seriesData", series)
            for i in json.loads((OUT / "frames" / f"{key}.json").read_text()):
                for v in (
                    ["front", "left_wrist", "right_wrist"]
                    if task == "sort"
                    else ["front", "wrist"]
                ):
                    self.assertGreater(
                        (OUT / "frames" / f"{key}-{v}-{i}.jpg").stat().st_size, 5000
                    )


if __name__ == "__main__":
    unittest.main()
