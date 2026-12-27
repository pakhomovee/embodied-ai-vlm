"""Overhead geometry, independent pattern matching, and delayed RGB. Requires Vulkan."""

import unittest

import cv2 as cv
import numpy as np

from scripts.home_copy_phone import (
    HOLES,
    HZ,
    K0,
    centroids,
    fit,
    identify,
    pixels,
    score,
)
from scripts.home_copy_replay import profile
from so101.simulator.home_copy import PHOTOMETRIC, PILOT, START, HomeCopy, phone_pose


class HomePhoneTests(unittest.TestCase):
    def test_holes(self):
        nominal = np.array([[x, y] for x in (57, 73) for y in (49, 62, 75, 88)])
        truth = nominal + [26, -17]
        gray = np.full((120, 140), 224, np.uint8)
        for xy in [*truth, (12, 18), (49, 75)]:
            cv.circle(gray, tuple(xy), 3, 42, -1)
        candidates = centroids(gray)
        np.testing.assert_allclose(identify(nominal, candidates), truth, atol=0.2)
        self.assertIsNone(identify(nominal, candidates[:6]))
        self.assertIsNone(identify(nominal, np.repeat(candidates[:1], 8, axis=0)))

    def test_registration(self):
        self.assertIs(profile(pilot=True)[1], PILOT)
        self.assertIs(profile(photometric=True)[1], PHOTOMETRIC)
        self.assertEqual(K0[0, 0], 775)
        k = np.array(PILOT["phone_K"], float)
        pose = phone_pose(PILOT)
        self.assertGreater(pose[2, 3], 625)
        self.assertLess(pose[2, 3], 655)
        np.testing.assert_allclose(pose, phone_pose(PHOTOMETRIC, k))
        xy = np.column_stack([PILOT["marks_xy_mm"], np.zeros(5)])
        err = pixels(PILOT, k, xy) - PILOT["marks_uv"]
        self.assertLess(np.sqrt(np.mean(np.sum(err**2, axis=-1))), 2.5)

    def test_fit_and_lag(self):
        ticks = np.arange(2 * HZ)
        # Non-planar, non-constant motion separates timing from projection.
        xyz = np.stack(
            (
                280 + 108 * np.cos(ticks / 41),
                87 * np.sin(ticks / 26),
                215 + 77 * np.cos(ticks / 35),
            ),
            1,
        )
        points = xyz[:, None, :] + HOLES - HOLES.mean(0)
        t = np.arange(48, 478, 3)
        obs = pixels(PILOT, np.array(PILOT["phone_K"]), points[t - 13])
        stats = score(PILOT, points, t / HZ, obs, PILOT)
        self.assertLess(stats["both"]["median_px"], 1e-6)
        self.assertGreater(stats["projection"]["median_px"], 5.0)
        params = fit(PILOT, points, t / HZ, obs)
        np.testing.assert_allclose(params["phone_K"], PILOT["phone_K"], atol=0.35)
        self.assertAlmostEqual(params["phone_lag_s"], 13 / HZ, places=4)

    def test_stream_checks(self):
        with self.assertRaisesRegex(ValueError, "timed_phone"):
            HomeCopy(timed_phone=True, config=PHOTOMETRIC)
        with self.assertRaisesRegex(ValueError, "timed_phone"):
            HomeCopy(timed_phone=True, visuals=False, config=PILOT)

    def test_both_views(self):
        sim = HomeCopy(config=PILOT, timed_phone=True, timed_wrist=True)
        frame = sim.observe()
        for key in ("wrist", "wrist_t", "phone", "phone_t"):
            self.assertIsNone(frame[key])
        with self.assertRaisesRegex(ValueError, "single-sample"):
            sim.read_phone(2)
        first = sim.render("phone")
        sim.step(np.array(START) + [20, 12, -10, 5, 0, -8], ticks=12)
        self.assertEqual(sim.read_phone(), (None, None))
        sim.step()
        frame = sim.observe()
        self.assertEqual(frame["phone_t"], 0)
        self.assertEqual(frame["wrist_t"], 0)
        self.assertGreater(np.count_nonzero(first != frame["phone"]), 10000)
        np.testing.assert_array_equal(first, sim.observe(hide_model=False)["phone"])
        sim.step(ticks=8)
        frame = sim.observe()
        self.assertEqual(frame["phone_t"], 8 / HZ)
        self.assertEqual(frame["wrist_t"], 8 / HZ)
        sim.place_arm(START)
        self.assertEqual(sim.read_phone(), (None, None))
        self.assertEqual(sim.read_wrist(), (None, None))
        sim.step(ticks=13)
        frame = sim.observe()
        self.assertEqual(frame["phone_t"], 21 / HZ)
        self.assertEqual(frame["wrist_t"], 21 / HZ)


if __name__ == "__main__":
    unittest.main()
