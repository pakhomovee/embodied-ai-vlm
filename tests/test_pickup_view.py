"""Offline geometry, measurement rejection and paired Lift regression checks."""

import copy
import json
import unittest

import numpy as np

from scripts import check_pickup_view as capture
from scripts import fit_pickup_view as fit
from scripts.check_home_lift import estimated_angle_difference, fill_border


class PickupView(unittest.TestCase):
    def test_fill_respects_real_black(self):
        im = np.array([[[0, 0, 0], [0, 0, 0], [50, 60, 70]]], np.uint8)
        mask = np.array([[0, 1, 0.5]], np.float32)
        np.testing.assert_array_equal(
            fill_border(im, mask), [[[187, 179, 168], [0, 0, 0], [144, 150, 154]]]
        )
        self.assertTrue(np.all(fill_border(im, mask, np.zeros_like(mask)) == [187, 179, 168]))
        with self.assertRaises(ValueError):
            fill_border(im, np.ones((8, 8)))

    def test_fixed_angle_shadow(self):
        profile = fit.load(fit.D / "installed-home-right.json")
        solution = fit.load(fit.D / "anchored/fit.json")
        for file in ("lift-pickup-shadow", "lift-border-shadow"):
            result = fit.load(fit.D / (file + ".json"))
            self.assertEqual(result["sent_commands"], 0)
            self.assertEqual(result["outside_console_home_tolerance"], [])
            self.assertEqual(len(result["samples"]), 5)
            for sample in result["samples"]:
                diff = estimated_angle_difference(profile, sample["ticks"], solution)
                np.testing.assert_allclose(diff, result["offline_coordinate_difference"])
                self.assertEqual(diff[-1], 0)
                self.assertLessEqual(sample["skew_ms"], 60)
                self.assertEqual(sample["fixed_rgb"]["first_five_close_votes"], 0)

    def test_components(self):
        im = np.zeros((480, 640, 3), np.uint8)
        im[100:181, 110:201, 2] = 180
        im[20:111, 500:639, 1] = 180
        self.assertIsNone(capture.silhouette(im, "green"))
        np.testing.assert_allclose(capture.silhouette(im, "red")["center_px"], [155, 140])
        im[130:181, 140:201] = 0
        self.assertIsNone(capture.silhouette(im, "red"))

    def test_stationarity(self):
        raw = fit.load(fit.D / "pickup-02.json")
        self.assertEqual(len(fit.measurements(raw)), 20)
        for error in ["skew", "torque", "drift", "cube"]:
            case = copy.deepcopy(raw)
            row = case["pairs"][-1]
            if error == "skew":
                row["skew_ms"] = 99
            if error == "torque":
                case["all_torque_off"] = False
            if error == "drift":
                row["ticks"][1] += 12
            if error == "cube":
                row["cubes"]["red"]["center_px"][1] += 20
            with self.subTest(error=error), self.assertRaises(ValueError):
                fit.measurements(case)
        with self.assertRaises(ValueError):
            fit.tip_from_outline([])
        with self.assertRaises(ValueError):
            fit.tip_from_outline(raw["edges"] * 2)

    def test_camera_fit(self):
        summary, model, camera = fit.compute()
        np.testing.assert_allclose(summary["fingertip_rectified_px"], [[255.5, 309]] * 2)
        original = summary["models"]["grid"]
        new = summary["models"]["anchored"]
        self.assertEqual(len(model["per_pose"]), 12)
        self.assertAlmostEqual(original["red"]["pickup-02"]["error_mm"], 8.05, delta=0.1)
        self.assertAlmostEqual(new["red"]["pickup-02"]["error_mm"], 2.16, delta=0.1)
        self.assertAlmostEqual(new["held_out_board_rms_px"], 12.34, delta=0.1)
        self.assertGreater(new["red"]["center"]["error_mm"], 10)
        np.testing.assert_allclose(fit.geo.mount(camera), model["gripper_from_opencv_camera_mm"], atol=1e-8)

    def test_simulation_pairs(self):
        def read(n):
            data = [
                json.loads(line)
                for line in (fit.D / f"near-lift-{n:02d}/results.jsonl").read_text().splitlines()
            ]
            by_case = {(r["variant"], r["seed"]): r for r in data}
            self.assertEqual(len(data), len(by_case))
            return by_case

        original = read(2) | read(3)
        ideal = read(4)
        fixed = read(5)
        self.assertEqual(len(original), 18)
        self.assertEqual(len(ideal), 9)
        self.assertEqual(set(fixed), set(original))
        self.assertEqual(sum(r["reason"] == "success" for r in original.values()), 11)
        self.assertEqual(sum(r["reason"] == "success" for r in fixed.values()), 18)
        self.assertEqual(sum(original[k]["reason"] == "success" for k in ideal), 4)
        self.assertEqual(sum(r["reason"] == "success" for r in ideal.values()), 9)
        ref = fixed["anchored", 0]["joint_offset"]
        for tests in [ideal, fixed]:
            for key, second in tests.items():
                first = original[key]
                for field in ("input_pose", "joint_offset", "red_xy_mm", "checkpoint", "task"):
                    self.assertEqual(first[field], second[field])
                delta = second["joint_offset"] if tests is ideal else ref
                if tests is fixed:
                    self.assertEqual(second["policy_correction"], ref)
                np.testing.assert_allclose(
                    np.array(first["settled_pose"]) + delta, second["settled_pose"], atol=1e-4, rtol=0
                )
