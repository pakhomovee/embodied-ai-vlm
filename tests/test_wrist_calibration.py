"""Numerical camera checks without camera devices or robot hardware."""

import json
import tempfile
import unittest
from itertools import count
from pathlib import Path
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from scripts import calibrate_wrist as calibration
from scripts.estimate_wrist_mount import estimate, rectify

K = np.array([[461.0, 0, 320.0], [0, 463.0, 242.0], [0, 0, 1.0]])
D = np.array([0.05, -0.06, 0.0, 0.0, 0.0])


def observations(flat=False):
    rng = np.random.default_rng(128)
    views = []
    for _ in range(500):
        # The real capture had more horizontal tilt coverage than vertical.
        r = rng.uniform(-1, 1, 3) * [0.082, 0.41, 0.15]
        if flat:
            r[:2] = 0
        center = [rng.uniform(-95, 95), rng.uniform(-50, 25), rng.uniform(260, 440)]
        t = center - cv.Rodrigues(r)[0] @ calibration.POINTS.mean(0)
        xy = cv.projectPoints(calibration.POINTS, r, t, K, D)[0][:, 0]
        if not calibration.quality(xy):
            views.append(xy + rng.normal(0, 0.08, xy.shape))
        if len(views) == 17:
            return np.array(views)
    raise RuntimeError("Too few synthetic views")


class WristCamera(unittest.TestCase):
    def test_partial_tilt_coverage(self):
        fit = calibration.solve(observations())
        self.assertLess(fit["test_rms_px"], 0.25)
        self.assertLess(fit["tilt_singular_values"][1], 0.28)
        held = [i for fold in fit["folds"] for i in fold["test"]]
        self.assertEqual(sorted(held), list(range(17)))
        np.testing.assert_allclose(fit["K"], K, atol=6)

    def test_inadequate_poses(self):
        invalid = [observations()[:6], np.repeat(observations()[:1], 17, axis=0), observations(flat=True)]
        for views in invalid:
            with self.assertRaises(ValueError):
                calibration.solve(views)

    def test_reject_bad_detection(self):
        xy = observations()
        xy[3, 5] += 48.0
        with self.assertRaises(ValueError):
            calibration.solve(xy)

    def test_board_identity(self):
        self.assertAlmostEqual(
            float(np.linalg.norm(calibration.POINTS[1] - calibration.POINTS[0])), 21.12, places=4
        )
        xy = observations()[0]
        self.assertEqual(calibration.distance(xy, xy[::-1]), 0.0)
        self.assertTrue(calibration.quality(None))
        self.assertTrue(calibration.quality(xy * 0.17))
        frame = np.full((480, 640, 3), 255, np.uint8)
        for i in range(10):
            for j in range(7):
                if (i + j) % 2 == 0:
                    frame[80 + 40 * j : 120 + 40 * j, 120 + 40 * i : 160 + 40 * i] = 0
        corners = calibration.find(frame)
        self.assertEqual(corners.shape, (54, 2))
        self.assertFalse(calibration.quality(corners))
        self.assertEqual(calibration.panel(frame, corners, 17, "Done", True).shape, (632, 908, 3))

    def test_mount_conventions(self):
        lens = {"K": K.tolist(), "D": D.tolist(), "size": [640, 480]}
        fit = estimate(lens, (255.0, 310.0))
        matrix = np.asarray(fit["gripper_from_camera_sapien_m"])
        self.assertGreater(matrix[1, 3], 0.0)
        self.assertLess(matrix[1, 0], 0.0)
        self.assertLess(matrix[2, 0], 0.0)
        self.assertAlmostEqual(np.linalg.det(matrix[:3, :3]), 1.0, places=6)
        np.testing.assert_allclose(fit["projection_after_px"], [255.0, 310.0], atol=0.01)
        revised = estimate(fit, (260.0, 310.0))
        np.testing.assert_allclose(revised["projection_after_px"], [260.0, 310.0], atol=0.01)
        self.assertEqual(revised["K"], fit["K"])
        with self.assertRaises(ValueError):
            estimate(lens, (402.0, 310.0))
        with self.assertRaises(ValueError):
            rectify(np.zeros((720, 1280, 3), np.uint8), fit)

    def test_device_is_specific(self):
        for devices in (["iPhone Camera"], ["USB HD Camera", "USB HD Camera"]):
            with (
                patch.object(calibration, "cameras", return_value=devices),
                patch.object(calibration, "LocalVideo") as video,
            ):
                with self.assertRaises(RuntimeError):
                    calibration.live(Path("unused"))
                video.assert_not_called()

    def test_auto_close_on_recorded_detections(self):
        # Replay coordinates only, two still frames per pose. A stalled preview
        # fails the test by exhausting the detections rather than waiting forever.
        points = calibration.ROOT / "output/mt01-wrist/corners.json"
        xy = np.asarray(json.loads(points.read_text())["views"], dtype=np.float32)
        ticks = count(1)
        closed = Mock()

        class Replay:
            thread = Mock()
            close = closed

            @property
            def latest(self):
                return next(ticks) * 0.4, None

        with (
            tempfile.TemporaryDirectory() as d,
            patch.object(calibration, "cameras", return_value=[calibration.DEVICE]),
            patch.object(calibration, "LocalVideo", return_value=Replay()),
            patch.object(calibration, "time") as clock,
            patch.object(calibration, "find", side_effect=np.repeat(xy, 2, axis=0)),
            patch.object(calibration, "panel"),
            patch.object(cv, "namedWindow"),
            patch.object(cv, "imshow"),
            patch.object(cv, "getWindowProperty", return_value=1),
            patch.object(cv, "waitKey", return_value=-1),
            patch.object(cv, "destroyAllWindows") as destroy,
            patch("builtins.print"),
        ):
            clock.monotonic.side_effect = (t * 0.4 for t in count(0))
            out = Path(d) / "preview"
            calibration.live(out)
            fit = json.loads((out / "lens.json").read_text())
            self.assertEqual(fit["views"], 16)
            self.assertLess(fit["test_rms_px"], 0.4)
            closed.assert_called_once()
            destroy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
