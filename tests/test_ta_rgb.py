"""Camera-only calibration and its paired evaluation protocol."""

import unittest

import cv2
import numpy as np

from scripts.ta_rgb_metrics import metrics
from so101.simulator import aligned
from so101.simulator.motor_physics import make_physical_env


class CameraProfileTests(unittest.TestCase):
    def test_station_and_copy(self):
        env = make_physical_env("sort")
        self.addCleanup(env.close)
        station = env.station
        self.assertIsNone(station.cameras.visual_profile)
        station.cameras.visual_profile = "typo"
        with self.assertRaisesRegex(ValueError, "Unknown camera profile"):
            aligned.validate(station)
        station.cameras.visual_profile = aligned.PROFILE
        aligned.validate(station)
        for side in ["left", "right"]:
            cfg = station.arm["ta"][side]
            focal = cfg["wrist_focal_px"]
            adjusted = aligned.wrist_optics(cfg, side)
            self.assertEqual(focal, cfg["wrist_focal_px"])
            self.assertGreater(adjusted["wrist_focal_px"], focal)
            pose = np.eye(4)
            moved = aligned.lens_pose(pose, adjusted)
            np.testing.assert_array_equal(pose, np.eye(4))
            np.testing.assert_allclose(moved.T[:3] @ moved[:, :3], np.eye(3), atol=1e-6)
            self.assertLess(np.linalg.norm(moved[:3, 3]), 0.002)
        station.cameras.width_px = 320
        with self.assertRaisesRegex(ValueError, "640x480"):
            aligned.validate(station)

    def test_overhead_map(self):
        y, x = np.mgrid[:480:20, :640:20].astype(np.float32)
        uv = np.stack([x, y], axis=2)
        corrected = aligned.front_grid(uv)
        np.testing.assert_array_equal(uv[..., 0], x)
        np.testing.assert_array_equal(uv[..., 1], y)
        self.assertLess(abs(corrected - uv).max(), 16)
        self.assertGreater(np.diff(corrected[..., 0], axis=1).min(), 18)
        self.assertGreater(np.diff(corrected[..., 1], axis=0).min(), 18)

    def test_deterministic_sensor(self):
        rgb = np.full((480, 640, 3), 191, dtype=np.uint8)
        cv2.rectangle(rgb, (210, 160), (430, 320), (190, 12, 22), -1)
        z = np.full(rgb.shape[:2], 0.30, dtype=np.float32)
        z[:60] = 0
        z[160:320, 210:430] = 0.09
        reference = rgb.copy(), z.copy()
        for side in ("front", "left", "right"):
            a = aligned.develop(rgb, z, side)
            self.assertEqual(a.dtype, np.uint8)
            self.assertEqual(a.shape, rgb.shape)
            self.assertGreater(int(a[220, 310, 0]), int(a[220, 310, 2]) + 35)
            aligned.develop(255 - rgb, z, "right")
            np.testing.assert_array_equal(a, aligned.develop(rgb, z, side))
        np.testing.assert_array_equal(rgb, reference[0])
        np.testing.assert_array_equal(z, reference[1])

    def test_measurements(self):
        a = np.full((480, 640, 3), 160, dtype=np.uint8)
        b = a.copy()
        b[200:250, 315:365, :] = [170, 20, 15]
        identical = metrics(b, b, "front", "lift")
        for k in ("mae", "level_gap", "contrast_gap", "dist", "miss", "rgb", "area_log"):
            self.assertEqual(identical[k], 0, k)
        self.assertAlmostEqual(identical["ssim"], 1, places=5)
        self.assertEqual(identical["edges"], 1)
        missing = metrics(b, a, "front", "lift")
        self.assertEqual(missing["miss"], 1)
        self.assertTrue(np.isnan(missing["dist"]))
        self.assertLess(missing["ssim"], 1)
        self.assertEqual(missing["edges"], 0)
        shift = metrics(b, np.roll(b, 7, axis=0), "front", "lift")
        self.assertAlmostEqual(shift["dist"], 7)
