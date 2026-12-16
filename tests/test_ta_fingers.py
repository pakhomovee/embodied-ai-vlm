"""Experimental finger geometry, actuation and self-contact regression tests."""
import unittest

import numpy as np

from scripts.replay_ta_fixed import replay_env
from so101.simulator import fingers


class FingerTests(unittest.TestCase):
    def test_triangle_spanning_two_cuts(self):
        points = np.array([[0., 0, 0], [3., 0, 0], [0., 3, 0]])
        tri = np.array([[0, 1, 2]])
        pieces = list(fingers.clipped_sections(points, tri, 0, [1, 2]))
        for i in (1, 2):
            for part in pieces[i-1:i+1]:
                edge = part[part[:, 0] == i]
                np.testing.assert_allclose(np.sort(edge[:, 1]), [0, 3-i])
        with self.assertRaises(ValueError):
            list(fingers.clipped_sections(points, tri, 0, [2, 1]))

    def test_two_independent_passive_jaws(self):
        env = replay_env("sort", 68, "ta_contact")
        try:
            fingers.configure(env, "both")
            env.capture_images = False
            env.reset(seed=9000000)
            for side, drive in env.drives.items():
                joints = drive.arm.get_active_joints()
                self.assertEqual(len(joints), 7)
                self.assertEqual(joints[-1].name, fingers.FLEX_JOINT)
                np.testing.assert_allclose(joints[-1].get_limits(), [[0, .001]])
                self.assertLess(abs(drive.arm.qpos[-1]), 1e-5)
                links = {link.name:link for link in drive.arm.get_links()}
                moving = links["moving_jaw_so101_v1_link"]
                self.assertAlmostEqual(moving.mass + links["moving_jaw_carrier"].mass, .012)
                self.assertEqual(len(moving.get_collision_shapes()), 4)
                for link in env.jaws_by_arm[side]:
                    for shape in link.get_collision_shapes():
                        groups = shape.get_collision_groups()
                        self.assertTrue(groups[2] & (1 << 14))
                        self.assertEqual(groups[3], 1 if side == "right" else 2)
        finally:
            env.close()
