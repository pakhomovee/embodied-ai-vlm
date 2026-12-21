"""Offline regression tests for the measured arm and the stationary Lift check."""

import json
import unittest

import numpy as np

from scripts import check_side_pose
from scripts.follower_ranges import normalized
from scripts.measure_follower import JOINTS, SNAPSHOT

DATA = SNAPSHOT.parent


def load(name):
    return json.loads((DATA / name).read_text())


class HomeReadback(unittest.TestCase):
    def test_only_limits_changed(self):
        before = load("pre-calibration-backup.json")["registers"]
        after = load("post-calibration-readback.json")["registers"]
        profile = load("installed-home-right.json")
        for joint in JOINTS:
            expected = before[joint].copy()
            for field in ("range_min", "range_max"):
                expected[field] = profile[joint][field]
            self.assertEqual(expected, after[joint])
            self.assertEqual(after[joint]["torque_enable"], 0)
        self.assertEqual(before["wrist_roll"], after["wrist_roll"])
        readback = load("lerobot-readback.json")
        self.assertTrue(readback["is_calibrated"] and readback["locks_restored"])
        q = normalized(profile, [readback["ticks"][name] for name in JOINTS])
        np.testing.assert_allclose(q, [readback["observation"][name + ".pos"] for name in JOINTS])

    def test_timed_angle_change(self):
        log = np.loadtxt(DATA / "side-timed-01.csv", delimiter=",", skiprows=1)
        for tag in [169, 170]:
            obs = load(f"side-{tag}-points.json")
            ticks, summary = check_side_pose.match_photo(log, obs["timestamp"])
            self.assertEqual(max(summary["spread_ticks"]), 0)
            raised = check_side_pose.compare_angles(
                obs, ticks, load("../follower-candidate.json"), load("offset-check.json")
            )
            diff = check_side_pose.compare_motion(
                [load(f"side-{n}-check.json") for n in (163, 164)], raised
            )
            self.assertLess(max(abs(np.array(diff["photo_minus_encoder_deg"]))), 2)

    def test_stationary_check(self):
        for report, flags in [("lift-shadow.json", ["wrist_flex"]), ("lift-adjusted.json", [])]:
            probe = load(report)
            self.assertEqual(probe["sent_commands"], 0)
            self.assertEqual(probe["outside_console_home_tolerance"], flags)
            self.assertEqual(len(probe["samples"]), 5)
            for row in probe["samples"]:
                self.assertLessEqual(row["skew_ms"], 60)
                self.assertTrue(np.isfinite(row["rgb"]["distance_px"]))
