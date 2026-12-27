"""Offline Home Copy motor and passive contact regressions."""

import unittest

import numpy as np

from so101.simulator.home_copy import CONFIG, PHYSICAL, ROOT, START, HomeCopy


class HomeServoTests(unittest.TestCase):
    def test_interface_and_delay(self):
        sim = HomeCopy([], config=PHYSICAL, visuals=False)
        self.assertEqual(sim.arm.dof, 7)
        self.assertEqual(len(sim.joints), 6)
        self.assertEqual(sim.state.shape, (6,))
        self.assertNotIn("servo", CONFIG)
        self.assertNotIn("drive_weights", PHYSICAL)
        with self.assertRaises(ValueError):
            sim.step([np.nan] * 6)
        cmd = sim.state.copy()
        cmd[0] += 10
        before = sim.state
        np.testing.assert_array_equal(sim.step(cmd, 0), before)
        self.assertGreater(abs(sim.step(ticks=5)[0] - cmd[0]), 9)
        self.assertLess(abs(sim.step(ticks=240)[0] - cmd[0]), 1)

    def test_reset_discards_history(self):
        sim = HomeCopy([], config=PHYSICAL, visuals=False)
        cmd = sim.state.copy()
        cmd[0] += 18
        sim.step(cmd, 25)
        sim.place_arm(START)
        np.testing.assert_allclose(sim.state, START, atol=0.001)
        np.testing.assert_allclose(sim.step(ticks=240), START, atol=0.15)

    @unittest.skipUnless((ROOT / "dataset/home-pilot").is_dir(), "pilot recordings required")
    def test_blue_replay_and_no_feedback(self):
        from unittest.mock import patch

        from scripts.home_copy_replay import read, replay

        result = replay("5", PHYSICAL)
        self.assertLess(np.mean(result["mae"][:5]), 0.18)
        self.assertLess(result["mae"][5], 0.25)
        self.assertGreater(result["peak_lift_mm"], 60)
        self.assertLess(result["end_difference_mm"], 12)
        # Alter every encoder sample after initialization. Only scores may change.
        f, m, s, y = read("5")
        y[1:, 1:] += 8
        with patch("scripts.home_copy_replay.read", return_value=(f, m, s, y)):
            changed = replay("5", PHYSICAL)
        self.assertGreater(min(changed["mae"]), 7)
        np.testing.assert_allclose(result["end_mm"], changed["end_mm"], atol=0.1)
        self.assertAlmostEqual(result["peak_lift_mm"], changed["peak_lift_mm"], delta=0.1)
