"""Wrist camera latency, alignment and invariance. Render test needs Vulkan."""

import unittest

import cv2 as cv
import numpy as np

from scripts.home_copy_timing import D, K, corners, evaluate, flow, warp
from so101.simulator.home_copy import PHOTOMETRIC, START, HomeCopy
from so101.simulator.home_stream import WristStream


class HomeTimingTests(unittest.TestCase):
    def test_stream(self):
        camera = WristStream(240, 0.0527)
        captured = []
        for tick in range(47):

            def capture(view, tick=tick):
                self.assertEqual(view, "wrist")
                captured.append(tick)
                return np.array([tick])

            if tick in (0, 22):
                camera.reset(tick, capture)
            else:
                camera.advance(tick, capture)
            image, t = camera.read()
            start = 0 if tick < 22 else 22
            if tick < start + 13:
                self.assertIsNone(image)
                self.assertIsNone(t)
            else:
                expected = start + (tick - start - 13) // 8 * 8
                self.assertEqual(t, expected / 240)
                self.assertEqual(image[0], expected)
                image[:] = -1
                self.assertEqual(camera.read()[0][0], expected)
        self.assertEqual(captured, [0, 8, 16, 22, 30, 38, 46])

    def test_opt_in(self):
        with self.assertRaisesRegex(ValueError, "timed_wrist"):
            HomeCopy(visuals=False, config=PHOTOMETRIC, timed_wrist=True)
        with self.assertRaisesRegex(ValueError, "timed_wrist"):
            HomeCopy(timed_wrist=True)

    def test_real_capture_and_state(self):
        scene = [("red", 220, 0, 0)]
        sim = HomeCopy(scene, config=PHOTOMETRIC, timed_wrist=True)
        ref = HomeCopy(scene, config=PHOTOMETRIC)
        self.assertNotIn("wrist_t", ref.observe())
        self.assertIsNone(sim.observe()["wrist"])
        with self.assertRaisesRegex(ValueError, "single-sample"):
            sim.observe(samples=2)
        first = sim.render("wrist")
        action = np.array(START) + [20, 15, -10, 15, 0, -8]
        for engine in (sim, ref):
            engine.step(action, 0)
            engine.step(ticks=12)
        self.assertEqual(sim.read_wrist(), (None, None))
        sim.step()
        ref.step()
        frame = sim.observe()
        self.assertEqual(frame["wrist_t"], 0)
        self.assertEqual(frame["t"], 13 / 240)
        np.testing.assert_array_equal(frame["wrist"], first)
        for engine in (sim, ref):
            engine.step(ticks=11)
        second = sim.render("wrist")
        for engine in (sim, ref):
            engine.step(ticks=13)
        image, t = sim.read_wrist()
        self.assertEqual(t, 24 / 240)
        self.assertGreater(np.abs(second.astype(float) - first).mean(), 1)
        np.testing.assert_array_equal(second, image)
        np.testing.assert_array_equal(sim.arm.get_qpos(), ref.arm.get_qpos())
        np.testing.assert_array_equal(
            sim.cubes[0].pose.to_transformation_matrix(),
            ref.cubes[0].pose.to_transformation_matrix(),
        )
        sim.place_arm(START)
        self.assertEqual(sim.read_wrist(), (None, None))
        sim.step(ticks=13)
        self.assertEqual(sim.read_wrist()[1], 37 / 240)

    def test_known_motion(self):
        # Taped corners in a synthetic image undergoing a known translation.
        frame = np.full((480, 640, 3), 220, np.uint8)
        cv.rectangle(frame, (210, 105), (249, 180), (25, 25, 25), -1)
        a, points = corners(frame)
        b, _ = corners(np.roll(frame, 7, axis=1))
        pts = flow(a, b, points)
        self.assertGreater(len(pts), 1)
        np.testing.assert_allclose(
            pts[:, 2:] - pts[:, :2], np.tile([7, 0], (len(pts), 1)), atol=0.1
        )
        self.assertEqual(flow(a, b, None).shape, (0, 4))

    def test_timing_recovery(self):
        # Known, non-constant velocity. Project independently using OpenCV.
        poses = np.tile(np.diag([1.0, -1.0, -1.0, 1.0]), (260, 1, 1))
        poses[:, 2, 3] = 200
        poses[:, 0, 3] = 25 * np.cos(np.arange(260) / 13)
        ticks = np.arange(32, 248, 8)
        p = poses[ticks - 13]
        xyz = np.c_[-p[:, 0, 3], np.zeros(len(ticks)), p[:, 2, 3]]
        uv = cv.projectPoints(xyz, np.zeros(3), np.zeros(3), K, D)[0][:, 0]
        obs = np.c_[ticks[:-1] / 240, ticks[1:] / 240, uv[:-1], uv[1:]]
        report = evaluate(obs, poses)
        self.assertEqual(report["fast"]["best_ticks"], 13)
        self.assertLess(report["all"]["delayed_px"], 0.001)
        self.assertGreater(report["fast"]["current_px"], 5)
        _, valid = warp(poses[:2], poses[:2], uv[:2])
        self.assertTrue(valid.all())
