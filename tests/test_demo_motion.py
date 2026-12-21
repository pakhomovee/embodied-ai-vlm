"""Offline demo alignment invariants."""

import json
import unittest

import numpy as np

from scripts.fit_demo_motion import (
    PROFILE,
    REPORT,
    TASKS,
    Track,
    interp,
    replay,
    timing,
)


class MotionTests(unittest.TestCase):
    def test_interpolation(self):
        path = np.arange(12.0).reshape(3, 2, 2)
        np.testing.assert_allclose(interp(path, 1.25), path[1] + 1)
        np.testing.assert_allclose(interp(path, 2), path[2])
        for t in (-0.1, 2.1):
            with self.assertRaises(ValueError):
                interp(path, t)

    def test_motion_sign_split_and_no_cross_episode_pairs(self):
        track = Track.__new__(Track)
        track.front = True
        track.ep = np.repeat([0, 1, 3], 12)
        track.t = np.tile(np.arange(12), 3)
        for actual in (-0.7, 0.4):

            def residual(lag, actual=actual):
                # Held-out motion intentionally favours a different shift.
                truth = np.where(track.ep == 3, -2.0, actual)
                diff = (track.t + lag) ** 2 - (track.t + truth) ** 2
                return np.column_stack((diff + 50, diff - 100))

            track.residual = residual
            result = timing([track])
            self.assertEqual(result["frames"], actual)
            self.assertEqual(result["test_pairs"], 9)
            self.assertEqual(result["train_episodes"], 2)

    def test_candidate_keeps_arm_and_control_unchanged(self):
        report = json.loads(REPORT.read_text())
        for task in TASKS:
            base = replay.replay_env(task, 3, PROFILE, geometry=True)
            after = replay.replay_env(task, 3, PROFILE, demo_motion=True)
            self.assertEqual(base.config.camera_timing, after.config.camera_timing)
            self.assertEqual(after.config.camera_timing.profile, "synchronized")
            self.assertEqual(len(report[task]), 3 if task == "sort" else 2)
            for view, row in report[task].items():
                self.assertGreater(row["test_n"], 0)
                self.assertAlmostEqual(
                    row["timing"]["ms"], row["timing"]["frames"] * 1000 / 30, places=2
                )
                if view == "front":
                    continue
                side = "left" if view.startswith("left") else "right"
                a, b = [env.config.setup.arm.ta[side] for env in (base, after)]
                for k in ("joint_delta_deg", "root_delta_world_mm"):
                    self.assertEqual(a[k], b[k])
                self.assertAlmostEqual(
                    b.wrist_focal_px, a.wrist_focal_px * np.exp(row["delta"][6] / 100)
                )
