"""The same front rays must drive the RGB, segmentation and center labels."""

import unittest
from dataclasses import replace

import cv2
import numpy as np

from so101.data.supervision import project
from so101.simulator.lens import distort, front_projection
from so101.simulator.setup import default_station
from so101.trainer.fast_env import setup


class TestFrontCamera(unittest.TestCase):
    def test_randomized_stack_regressions(self):
        for small in (True, False):
            for seed in (13010014, 13010045, 13010089):
                with self.subTest(small=small, seed=seed):
                    env, *_ = setup("stack", seed, small=small, training=False)
                    c = env.station.cameras
                    fx, fy, sampling = front_projection(c)
                    self.assertGreater(fx, 0.45 * c.width_px)
                    self.assertGreater(fy, 0.55 * c.height_px)
                    self.assertEqual(sampling.dtype, np.float32)
                    self.assertEqual(sampling.shape, (c.height_px, c.width_px, 2))
                    self.assertTrue((sampling >= 0).all())
                    self.assertTrue(
                        (sampling <= [c.width_px - 1, c.height_px - 1]).all()
                    )

    def test_forward_labels_invert_render_map_including_corners(self):
        base = default_station().cameras
        pose = (np.zeros(3), np.eye(3))
        for f in (0.97, 1.0, 1.03):
            c = replace(base, fx_px=f * base.fx_px, fy_px=f * base.fy_px)
            w, h = c.width_px, c.height_px
            k = np.array([[c.fx_px, 0, c.cx_px], [0, c.fy_px, c.cy_px], [0, 0, 1]])
            fx, fy, sampling = front_projection(c)
            x = (sampling[..., 0] - w / 2) / fx
            y = (sampling[..., 1] - h / 2) / fy
            self.assertTrue((np.diff(x, axis=1) > 0).all())
            self.assertTrue((np.diff(y, axis=0) > 0).all())
            for i in (0, h // 2, h - 1):
                for j in (0, w // 2, w - 1):
                    point = np.array([1.0, -x[i, j], -y[i, j]])
                    pixel = project(point, pose, k, c.distortion, np.array([w, h]))
                    np.testing.assert_allclose(pixel * [w, h], [j, i], atol=0.001)

    def test_preserve_course_calibration_in_center(self):
        d = np.array(default_station().cameras.distortion)
        rays = np.array(
            [[0.0, 0.0, 1.0], [0.7, 0.0, 1.0], [-0.4, 0.5, 1.0], [0.1, -0.65, 1.0]]
        )
        expected, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), np.eye(3), d)
        actual = np.column_stack(distort(rays[:, 0], rays[:, 1], d))
        np.testing.assert_allclose(actual, expected[:, 0], atol=1e-12)
