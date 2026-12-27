"""Offline checks for the second Home Copy profile and independent replay audit."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np
import sapien

from so101.simulator.home_contact import rounded_vertices
from so101.simulator.home_copy import CONFIG, PHYSICAL, REFINED, ROOT, HomeCopy
from so101.simulator.home_servo import HomeServo


class RefinedTests(unittest.TestCase):
    def test_bus_truncates_absolute_ticks(self):
        ranges = REFINED["encoder_ranges"]
        self.assertNotIn("encoder_ranges", CONFIG)
        self.assertNotIn("encoder_ranges", PHYSICAL)
        targets = np.array(
            [[0, -0.01, 0.02, -0.12, 0, 50], [12, 3, 25, -34, -41, 101.0]]
        )
        q = targets.copy()
        result = HomeServo.encoder_targets(q, ranges)
        for row, out in zip(targets, result, strict=True):
            for i, (lo, hi) in enumerate(ranges[:5]):
                mid = (lo + hi) / 2
                actual = int(row[i] * 4095 / 360 + mid)
                self.assertAlmostEqual(out[i], (actual - mid) * 360 / 4095)
        np.testing.assert_allclose(result[:, 5], [671 * 100 / 1343, 100])
        np.testing.assert_array_equal(q, targets)
        with self.assertRaises(ValueError):
            HomeServo.encoder_targets(targets[:, :5], ranges)
        with self.assertRaises(ValueError):
            HomeServo.encoder_targets(targets, [[1, 1]] * 6)

    def test_delayed_goals_and_observations(self):
        sim = HomeCopy([], config=REFINED, visuals=False)
        self.assertEqual(sim.state.shape, (6,))
        before = sim.state.copy()
        cmd = before.copy()
        cmd[0] += 8
        np.testing.assert_array_equal(sim.step(cmd, 0), before)
        expected = HomeServo.encoder_targets(cmd, REFINED["encoder_ranges"])
        np.testing.assert_allclose(sim.servo.request, expected)
        self.assertGreater(abs(sim.step(ticks=3)[0] - cmd[0]), 7.5)
        self.assertLess(abs(sim.step(ticks=240)[0] - cmd[0]), 1.0)
        sim.place_arm(before)
        np.testing.assert_allclose(sim.state, before, atol=1e-4)
        np.testing.assert_allclose(sim.servo.history[0], before, atol=1e-4)

    def test_flat_faces_and_real_gravity(self):
        points = rounded_vertices(14.5, 0.65)
        self.assertEqual(points.shape, (56, 3))
        np.testing.assert_allclose(points.min(axis=0), -14.5)
        np.testing.assert_allclose(points.max(axis=0), 14.5)
        self.assertEqual(np.sum(points[:, 2] == 14.5), 4)
        with self.assertRaises(ValueError):
            rounded_vertices(14.5, 15)
        sim = HomeCopy(config=REFINED, visuals=False)
        sim.step(ticks=2 * sim.hz)
        top = sim.cubes[-1]
        self.assertAlmostEqual(top.pose.p[2], 3.5 * 0.029, delta=0.001)
        body = top.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        self.assertAlmostEqual(
            body.mass, 0.029**3 * REFINED["cube_density"], delta=0.0002
        )
        body.set_linear_velocity([0, 0.6, 0])
        sim.step(ticks=sim.hz)
        self.assertLess(top.pose.p[2], 0.03)

    def test_pose_fit_with_visible_side(self):
        from scripts.home_copy_outline import fit_outline, project_outline

        h = np.array([[1.5, -0.1, 20.0], [0.1, 1.5, 100.0], [0.0003, 0, 1.0]])
        eye = np.array([210.0, -80.0, 500.0])
        seed = [149.5, 40.4, 13]
        blank = np.zeros((240, 320, 3), np.uint8)
        with self.assertRaises(ValueError):
            fit_outline(blank, h, eye, seed)
        uv = project_outline([150, 40, np.deg2rad(12)], h, eye)
        # Rasterize at 4x so the fill operation's one-pixel stroke does
        # not change the size of the synthetic block by nearly a millimeter.
        canvas = np.zeros((960, 1280, 3), np.uint8)
        hull = cv.convexHull(np.rint((uv * 4 + 1.5) * 16).astype(np.int32))
        cv.fillConvexPoly(canvas, hull, (255, 190, 0), cv.LINE_AA, 4)
        image = cv.resize(canvas, (320, 240), interpolation=cv.INTER_AREA)
        pose = fit_outline(image, h, eye, seed)
        self.assertLess(np.linalg.norm(pose[:2] - [150, 40]), 0.5)
        self.assertAlmostEqual(pose[2], 12, delta=1)

    def test_release_and_separate_nudge(self):
        from scripts.home_servo_audit import landing_metrics

        blocks = np.tile(np.eye(4), (150, 1, 1))
        contacts = np.zeros((150, 3), bool)
        contacts[:11, :2] = True
        contacts[16:, 2] = True
        blocks[16:, 0, 3] = 0.001
        contacts[80:84, 0] = True
        blocks[84:, 0, 3] = 0.005
        row = landing_metrics(blocks, contacts, 10)
        self.assertEqual(row["ground_delay_ms"], 25)
        self.assertAlmostEqual(row["landing_mm"], 1)
        self.assertAlmostEqual(row["after_landing_mm"], 4)
        self.assertEqual([c["finger"] for c in row["later_contacts"]], ["fixed"])
        self.assertEqual(landing_metrics(blocks, contacts & False, 10), {})

    @unittest.skipUnless(
        (ROOT / "dataset/home-pilot").is_dir(), "pilot recordings required"
    )
    def test_command_only_replay(self):
        from scripts.home_copy_replay import read, replay

        result = replay("2", REFINED)
        self.assertLess(np.mean(result["mae"][:5]), 0.18)
        self.assertGreater(result["peak_lift_mm"], 30)
        f, m, s, y = read("2")
        y[1:, 1:] += 8
        with patch("scripts.home_copy_replay.read", return_value=(f, m, s, y)):
            changed = replay("2", REFINED)
        self.assertGreater(min(changed["mae"]), 7)
        np.testing.assert_allclose(result["end_mm"], changed["end_mm"], atol=0.1)
        self.assertAlmostEqual(
            result["peak_lift_mm"], changed["peak_lift_mm"], delta=0.1
        )
