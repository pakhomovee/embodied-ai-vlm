"""Numerical home calibration and policy frame conversion. No hardware."""

import json
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from scripts import mt01_home_ta as home
from scripts.mt01_horizontal_fit import MEASUREMENTS, fit_pan
from scripts.mt01_wrist_projection import FIT, aligned_offset, matches_home_offset


class HorizontalFit(unittest.TestCase):
    def setUp(self):
        self.fit = json.loads(FIT.read_text())
        self.profile = json.loads((home.D / "installed-home-right.json").read_text())
        self.base = home.home_correction(self.profile)

    def test_validation_cube_is_held_out(self):
        observations = json.loads(MEASUREMENTS.read_text())
        result = fit_pan(observations, self.fit)
        self.assertAlmostEqual(result["fitted_pan_delta_deg"], 1.973, places=2)
        self.assertEqual(result["configured_pan_delta_deg"], 2.)
        for sample in result["wrist_minus_phone_depth_left_mm"]:
            self.assertGreater(sample["before"][1], 6.)
            self.assertLess(abs(sample["after"][1]), 1.)
        observations["positions"][-1]["wrist_uv_px"][1] += 12
        other = fit_pan(observations, self.fit)
        self.assertEqual(result["fitted_pan_delta_deg"], other["fitted_pan_delta_deg"])
        self.assertNotEqual(result["wrist_minus_phone_depth_left_mm"], other["wrist_minus_phone_depth_left_mm"])

    def test_accept_original_and_corrected_logs_without_adding_pan_twice(self):
        aligned = aligned_offset(self.base, self.fit)
        np.testing.assert_allclose(aligned - self.base, [2, 0, 0, 0, 0, 0])
        self.assertTrue(matches_home_offset(self.base, self.fit))
        self.assertTrue(matches_home_offset(aligned, self.fit))
        self.assertFalse(matches_home_offset(aligned + [0, 1, 0, 0, 0, 0], self.fit))
        with self.assertRaisesRegex(ValueError, "different joint offsets"):
            aligned_offset(aligned, self.fit)

    def test_round_trip_does_not_add_a_constant_motor_command(self):
        p = Mock(step=1, stride=5)
        p.model.base = torch.nn.Identity()
        p.get_action.side_effect = lambda obs: obs["state"]["right_arm"] + [.25, 0, 0, 0, 0, 0]
        wrapper = home.CorrectedLift(p, self.base)
        pose = np.asarray(home.ta.TASKS["lift"].homes["right_arm"])
        target = wrapper.get_action({"state": {"right_arm": pose}})
        seen = p.get_action.call_args.args[0]["state"]["right_arm"]
        np.testing.assert_allclose(seen - pose, [8.34070656, -4.3, -5.1, -.8, 0, 0])
        np.testing.assert_allclose(target - pose, [.25, 0, 0, 0, 0, 0], atol=1e-10)
        self.assertAlmostEqual(self.base[0], 6.34070656)
