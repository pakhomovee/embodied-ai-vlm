"""Offline geometry regression checks for the side view."""

import json
import unittest
from copy import deepcopy

import numpy as np

from scripts import check_side_pose as side


class SidePose(unittest.TestCase):
    def test_motion_checks_change_independent_of_zero(self):
        baseline = {
            "joint_order": ["shoulder_lift", "elbow_flex"],
            "encoder_ticks": [900, 2900],
            "side_degrees": [-109, 90],
        }
        new = dict(
            baseline,
            encoder_ticks=[2100, 1900],
            side_degrees=np.array([-109, 90]) + np.array([1200, -1000]) * side.geo.SCALE,
        )
        change = side.compare_motion([baseline], new)
        np.testing.assert_allclose(change["photo_minus_encoder_deg"], 0, atol=1e-8)
        with self.assertRaisesRegex(ValueError, "different poses"):
            side.compare_motion([baseline, new], new)

    def test_match_stationary_camera_time(self):
        t = np.linspace(0, 3, 51)
        rows = np.column_stack((t, t * 0 + 5, np.full((len(t), 6), 2005), 100 + t))
        at = "1970-01-01T08:01:41.5+08:00"
        q, summary = side.match_photo(rows, at)
        np.testing.assert_allclose(q, 2005)
        self.assertGreater(summary["samples"], 15)
        with self.assertRaisesRegex(ValueError, "Missing readings"):
            side.match_photo(rows[:25], at)
        rows[26, 3] += 15
        with self.assertRaisesRegex(ValueError, "moved"):
            side.match_photo(rows, at)

    def test_two_folded_views(self):
        d = side.geo.OUT / "manual-check"

        def read(name):
            return json.loads((d / name).read_text())

        results = []
        for n in (163, 164):
            r = side.compare(
                read(f"side-{n}-points.json"),
                read("side-after-01.json"),
                read("side-after-02.json"),
                read("../follower-candidate.json"),
                read("offset-check.json"),
            )
            self.assertLess(r["elbow_above_shoulder_mm"], -8)
            self.assertGreater(r["comparisons"]["grid_fit"]["elbow_above_shoulder_mm"], 7)
            results.append(r["side_degrees"])
        self.assertLess(np.max(np.ptp(results, axis=0)), 1.0)

    def test_folded_and_camera_roll(self):
        for shoulder, elbow in [(-100, 89), (-105, 96), (0, 0), (12, -32)]:
            s, c = np.sin(0.07), np.cos(0.07)
            basis = np.array([[c, -s], [-s, -c]])
            pixels = side.hinge_points(shoulder, elbow) @ basis * 2.45 + [320, 480]
            level = np.array([[10, 0], [100, 0]]) @ basis
            angles, scale = side.estimate(pixels, level)
            np.testing.assert_allclose(angles, [shoulder, elbow], atol=0.005)
            np.testing.assert_allclose(scale, 2.45, atol=1e-5)

    def test_rendered_reference(self):
        # Approximate hinge centers read from output/mt01-wrist/step-2-side.png.
        q, scale = side.estimate([[369, 520], [423, 286], [706, 275]], [[170, 675], [1060, 670]])
        self.assertLess(np.max(abs(q)), 1.5)
        self.assertLess(np.ptp(scale), 0.06)

    def test_stationary_required(self):
        before = json.loads((side.geo.OUT / "manual-check/follower-after-check.json").read_text())
        after = deepcopy(before)
        after["registers"]["elbow_flex"]["position_ticks"] -= 10
        with self.assertRaisesRegex(ValueError, "Pose differed"):
            side.compare({}, before, after, {}, {})
        after["registers"]["elbow_flex"]["torque_enable"] = 1
        with self.assertRaisesRegex(ValueError, "relaxed"):
            side.compare({}, before, after, {}, {})

    def test_unusable_landmarks(self):
        with self.assertRaises(ValueError):
            side.estimate([[5, 6], [5, 6], [110, 30]], [[1, 0], [100, 0]])
