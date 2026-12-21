"""Verify inverse sensor warp against the calibrated pinhole camera in SAPIEN."""

import unittest

import numpy as np

from scripts.geometry_fit import PROFILE, replay
from so101.data.supervision import project
from so101.simulator.wrist import OPTICAL, wrist_lens


class WristTests(unittest.TestCase):
    def test_pinhole_and_fold(self):
        self.assertEqual(wrist_lens(320, 240, {"wrist_focal_px": 1200}), (600, None))
        with self.assertRaises(ValueError):
            wrist_lens(640, 480, {"wrist_focal_px": 400, "wrist_k1": -1.0})

    def test_raster_projection(self):
        env = replay.replay_env("sort", 43, PROFILE, wrist_fit=True)
        try:
            replay.initialize(env, replay.cases(PROFILE)["sort", 43])
            for side, camera in [
                ("left", env.world.left_wrist),
                ("right", env.world.wrist),
            ]:
                cal = env.station.arm.ta[side]
                warp = env.world.wrist_maps[side]
                self.assertTrue((warp >= 0).all() and (warp <= [639, 479]).all())
                f = cal.wrist_focal_px
                mat = np.array([[f, 0, 320], [0, f, 240], [0, 0, 1.0]])
                k = camera.get_intrinsic_matrix()
                pose = camera.global_pose.to_transformation_matrix()
                p, r = pose[:3, 3], pose[:3, :3]
                for u, v in [(0, 0), (639, 479), (320, 240), (580, 112), (180, 435)]:
                    ray = (warp[v, u] - k[:2, 2]) / k.diagonal()[:2]
                    point = p + r @ OPTICAL @ np.r_[ray, 1.0] * 0.16
                    uv = project(
                        point,
                        (p, r),
                        mat,
                        np.array([cal.wrist_k1, 0.0, 0.0, 0.0]),
                        np.ones(2),
                    )
                    np.testing.assert_allclose(uv, [u, v], atol=0.01)
        finally:
            env.close()
