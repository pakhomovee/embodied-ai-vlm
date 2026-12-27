"""Home Copy photometry and invariance checks. Render tests require Vulkan."""

import argparse
import unittest
from unittest.mock import DEFAULT, Mock

import cv2 as cv
import numpy as np

from scripts.home_copy_optics import edge_strength, metrics
from scripts.home_copy_replay import add_profiles, profile
from so101.simulator.home_copy import PHOTOMETRIC, REFINED, HomeCopy
from so101.simulator.home_optics import (
    PARAMETERS,
    features,
    illumination,
    response,
    wrist_rgb,
)


class HomeOpticsTests(unittest.TestCase):
    def test_calibration_is_opt_in(self):
        self.assertNotIn("wrist_light", REFINED)
        self.assertEqual(
            {k: v for k, v in PHOTOMETRIC.items() if k != "wrist_light"}, REFINED
        )
        parser = argparse.ArgumentParser()
        add_profiles(parser)
        args = parser.parse_args(["--photometric"])
        self.assertIs(profile(**vars(args))[1], PHOTOMETRIC)
        self.assertIs(profile(refined=True)[1], REFINED)
        self.assertEqual(tuple(PHOTOMETRIC["wrist_light"]["response"]), PARAMETERS)

    def test_sensor_fit_matches_rendering(self):
        rng = np.random.default_rng(13)
        raw = rng.uniform(0.03, 1, (120, 160, 3)).astype(np.float32)
        depth = np.full(raw.shape[:2], 0.16, np.float32)
        depth[0] = 0
        warp = np.indices(depth.shape, dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
        q = PHOTOMETRIC["wrist_light"]
        cfg = q["response"]
        base, fields = features(raw * 0.8, raw, depth, warp)
        output = response(base, illumination(fields, cfg), cfg)
        samples = fields.reshape(-1, fields.shape[-1]).astype(float)
        fit = response(
            base.reshape(-1, 3).astype(float), illumination(samples, cfg), cfg
        )
        np.testing.assert_allclose(fit.reshape(output.shape), output, atol=1.0e-6)
        image = wrist_rgb(raw * 0.8, raw, depth, warp, q)
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image.shape, raw.shape)
        self.assertEqual(depth[0, 0], 0)

    def test_color_metric_does_not_ignore_a_missing_cube(self):
        real = np.zeros((120, 160, 3), np.uint8)
        real[20:100, 30:110, 0] = 255
        blank = np.zeros_like(real)
        result = metrics([real, blank, real], "red")
        self.assertGreater(result["cube"][0], 50)
        self.assertEqual(result["cube"][1], 0)
        self.assertGreater(
            edge_strength(real), edge_strength(cv.GaussianBlur(real, (15, 15), 2))
        )

    def test_camera_isolation_and_light_restoration(self):
        sim = HomeCopy([("red", 220.0, 0.0, 0)], config=PHOTOMETRIC)
        phone = sim.render("phone")
        wrist = sim.render("wrist")
        before = sim.arm.get_qpos().copy()
        block = sim.cubes[0].pose.to_transformation_matrix()
        with self.assertRaises(ValueError):
            sim.render("phone", 0)
        raw, _, clear = sim._capture("wrist", 1, wrist_light=sim.cfg["wrist_light"])
        self.assertGreater(float(np.mean(clear - raw)), 0.005)
        self.assertGreater(
            float(np.mean(np.abs(wrist.astype(float) - sim.render("wrist", 3)))), 0.1
        )
        np.testing.assert_array_equal(sim.render("phone"), phone)
        np.testing.assert_array_equal(sim.render("wrist"), wrist)
        np.testing.assert_array_equal(before, sim.arm.get_qpos())
        np.testing.assert_array_equal(
            block, sim.cubes[0].pose.to_transformation_matrix()
        )

        # A camera failure during the clear pass must not blank the next image.
        camera = sim.views["wrist"]
        faulty = Mock(wraps=camera)
        faulty.take_picture.side_effect = [DEFAULT, RuntimeError("injected error")]
        sim.views["wrist"] = faulty
        with self.assertRaisesRegex(RuntimeError, "injected error"):
            sim.render("wrist")
        sim.views["wrist"] = camera
        np.testing.assert_array_equal(sim.render("phone"), phone)
