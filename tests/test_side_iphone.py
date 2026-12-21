"""Home shelf geometry, including the two Continuity Camera zooms. No device I/O."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2 as cv
import numpy as np

from scripts import align_iphone as phone, mt01_home_ta as ta
from scripts.check_home_lift import front_map
from scripts.phone_reseat import ShelfTape, remap_front
from so101.config import compose_run


def scene(zoom=1.0, cal=None):
    cal = phone.shelf_calibration() if cal is None else cal
    image = np.full((720, 1280, 3), (168, 179, 187), np.uint8)
    center = np.asarray(cal["raw_K"])[:2, 2]

    def pixels(points):
        return np.rint((phone.project(points, cal) - center) * zoom + center).astype(np.int32)

    for a, b, c, d in phone.TAPES.values():
        points = [[a, c, 0], [a, d, 0], [b, d, 0], [b, c, 0]]
        cv.fillConvexPoly(image, pixels(points), (20, 20, 20))
    cv.circle(image, tuple(pixels([[250, 2, 14.5]])[0]), 8, (30, 30, 215), -1)
    return image


class SidePhone(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.st = compose_run("lift_env").setup
        cls.grid = front_map(cls.st)

    def test_pipeline_warp_preserves_orientation_and_maps_ta_landmarks(self):
        from console.mt06_b import home_arm

        cal = phone.shelf_calibration()
        grid = ta.calibrated_front_map(cal)
        dx = np.diff(grid, axis=1)[:-1]
        dy = np.diff(grid, axis=0)[:, :-1]
        det = dx[..., 0] * dy[..., 1] - dx[..., 1] * dy[..., 0]
        self.assertTrue(np.all(det * np.sign(det[240, 320]) > 0))

        points = np.array([[159., -90., 15.], [341., 94., 15.], [250., 0., 15.]])
        pixels = home_arm.c.project(points + home_arm.front.HOME_ORIGIN,
                                    home_arm.c.reference_pose("single"))
        mapped = cv.remap(grid, pixels.astype(np.float32)[None], None, cv.INTER_LINEAR)[0]
        np.testing.assert_allclose(mapped, phone.project(points, cal), atol=.1)

    def test_surveyed_corners_and_coverage(self):
        ref = [[158, 95, 0], [342, 95, 0], [158, -91, 0], [342, -91, 0]]
        # Tape intersections measured on a separate iPhone connection after
        # the 16 December move, at the nominal feed zoom.
        seen = [[352.61, 245.83], [491.51, 471.09], [117.99, 387.01], [261.32, 615.17]]
        np.testing.assert_allclose(phone.project(ref, phone.shelf_calibration()), seen, atol=2.2)
        coverage = np.all((self.grid >= 0) & (self.grid <= (1279, 719)), axis=-1)
        self.assertGreater(coverage.mean(), 0.90)
        image = remap_front(np.zeros((720, 1280, 3), np.uint8), self.grid)
        np.testing.assert_array_equal(image[coverage], 0)
        # The outermost pixel interpolates between the feed and the fill.
        outside = np.any((self.grid <= -1) | (self.grid >= (1280, 720)), axis=-1)
        self.assertTrue(outside.any())
        self.assertTrue(np.all(image[outside] == (168, 179, 187)))

    def test_previous_side_position_is_preserved(self):
        path = Path(__file__).resolve().parents[1] / "configs/mt01_home_front_20261215.json"
        previous = json.loads(path.read_text())
        ref = [[158, 95, 0], [342, 95, 0], [158, -91, 0], [342, -91, 0]]
        seen = [[359, 238], [493, 466], [121, 373], [259, 604]]
        np.testing.assert_allclose(phone.project(ref, previous), seen, atol=2.2)
        current = phone.shelf_calibration()
        self.assertNotEqual(previous["profile"], current["profile"])
        for key in ("size", "raw_K", "raw_distortion_k1_k2_p1_p2_k3"):
            self.assertEqual(previous[key], current[key])

    def test_zoom_and_loss(self):
        for zoom in (1, 1.038):
            with self.subTest(zoom=zoom):
                frame = scene(zoom)
                reg = ShelfTape()
                reg.update(frame, 0)
                self.assertFalse(reg.valid)
                reg.update(frame, 0.6)
                self.assertTrue(reg.valid, reg.offsets)
                self.assertAlmostEqual(reg.zoom, zoom, delta=0.005)
                image = reg.warp(frame, self.grid)
                y, x = np.where(image[:, :, 2] > 200)
                np.testing.assert_allclose([x.mean(), y.mean()], [114.54, 247.81], atol=1.5)
                locked = reg.zoom
                reg.update(np.zeros_like(frame), 1.2)
                self.assertFalse(reg.valid)
                reg.update(scene(1.038 if zoom == 1 else 1), 1.8)
                self.assertFalse(reg.valid)
                self.assertEqual(reg.zoom, locked)

    def test_old_shelf_does_not_match(self):
        frame = scene(cal=phone.CAL)
        reg = ShelfTape()
        for t in (0, 0.7, 1.4):
            reg.update(frame, t)
            self.assertFalse(reg.valid)

    def test_worker_locks_per_stream_and_preserves_receipt_time(self):
        latest = {}
        stop = Mock()
        stop.is_set.side_effect = [False, False, True]
        stream = Mock()
        stream.process.poll.return_value = None
        results = []
        frames = [scene(1.038), scene()]
        calls = 0

        def wait(interval):
            nonlocal calls
            if interval == 1:
                self.assertNotIn(ta.FRONT, latest)
                return False
            session, i = divmod(calls, 4)
            calls += 1
            if i:
                stamp, value = latest[ta.FRONT]
                self.assertEqual(stamp, 10 * session + (i - 1) * 0.3)
                if i == 3:
                    y, x = np.where(value[:, :, 2] > 200)
                    results.append([x.mean(), y.mean()])
                    return True
            stream.latest = (10 * session + i * 0.3, frames[session])
            return False

        stop.wait.side_effect = wait
        with patch.object(ta, "LocalVideo", return_value=stream), patch.object(ta.ta, "log_run") as log:
            ta.capture(ta.FRONT, None, latest, stop)
        self.assertEqual(stream.close.call_count, 2)
        self.assertEqual(len(log.call_args_list), 2)
        for call in log.call_args_list:
            self.assertTrue(call.kwargs["verified"])
        np.testing.assert_allclose(results, [[114.54, 247.81]] * 2, atol=1.5)
