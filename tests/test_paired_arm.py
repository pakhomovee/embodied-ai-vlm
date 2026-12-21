import unittest

import numpy as np

from scripts.paired_arm.camera import convert, g, nominal, start
from scripts.paired_arm.common import PROFILE, base, replay, split
from scripts.paired_arm.reconstruct import blind
from scripts.phase4.synthetic import exercise
from so101.simulator.wrist import wrist_lens


class PairedTest(unittest.TestCase):
    def test_reference(self):
        ref = nominal()
        for side in ["left", "right"]:
            q = start("sort", side)
            q[8:15] = convert(ref, side, np.zeros(9))
            for a, b in zip(g.optics(q, side), g.optics(ref, "right"), strict=True):
                np.testing.assert_allclose(a, b, atol=1e-6)

    def test_optical_center(self):
        f, m = wrist_lens(
            640,
            480,
            {
                "wrist_focal_px": 1200,
                "wrist_k1": -0.495,
                "wrist_center_shift_px": [5, -5],
            },
        )
        np.testing.assert_allclose(m[235, 325], [320, 240], atol=0.001)
        self.assertTrue(((m >= 0) & (m <= [639, 479])).all())
        self.assertLess(f, 1200)
        with self.assertRaises(ValueError):
            wrist_lens(
                640, 480, {"wrist_focal_px": 1200, "wrist_center_shift_px": [6, 0]}
            )

    def test_omit(self):
        obs = [tuple(np.ones(2) for _ in range(7))] * 2
        a, b = blind(obs, 1)
        self.assertIs(a, obs[0])
        self.assertFalse(any(np.any(v) for v in b[3:6]))
        self.assertTrue(b[6].all())

    def test_recovery(self):
        for result in exercise(temporal=True).values():
            med, p90, _ = result["position_mm"]
            self.assertLess(med, 1)
            self.assertLess(p90, 3)

    def test_profile(self):
        self.assertEqual([split(i) for i in [0, 1, 3]], ["train", "validation", "test"])
        for paired in [False, True]:
            env = replay.replay_env(
                "sort", 51, PROFILE, paired_arm=paired, wrist_fit=not paired
            )
            try:
                replay.initialize(env, replay.cases(PROFILE)["sort", 51])
                for s, d in env.drives.items():
                    limits = np.rad2deg([j.get_limits()[0] for j in d.joints])
                    self.assertAlmostEqual(
                        limits[1, 0], -104.5 if paired else -100, places=3
                    )
                    self.assertAlmostEqual(
                        limits[3, 1], 103 if paired else 95, places=3
                    )
                    np.testing.assert_allclose(
                        d.offset_deg, base("sort", s)["joint_delta_deg"]
                    )
            finally:
                env.close()
