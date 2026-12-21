import unittest

import numpy as np

from scripts.mount_fit.fit import OPT
from scripts.paired_arm.common import PROFILE, base, replay
from so101.simulator.cameras import wrist_board_pose
from so101.simulator.wrist import OPTICAL


class UnifiedTests(unittest.TestCase):
    def test_conflict(self):
        with self.assertRaises(ValueError):
            replay.replay_env(
                "sort", 1, PROFILE, unified_calibration=True, wrist_fit=True
            )

    def test_cam(self):
        for task in ["sort", "lift", "stack"]:
            env = replay.replay_env(task, 3, PROFILE, unified_calibration=True)
            try:
                replay.initialize(env, replay.cases(PROFILE)[task, 3])
                for s, d in env.drives.items():
                    m = env.station.arm.ta[s]
                    for key in ["root_delta_world_mm", "joint_delta_deg"]:
                        np.testing.assert_allclose(m[key], base(task, s)[key])
                    self.assertNotIn("simulation_travel_deg", env.station.arm)
                    camera = env.world.left_wrist if s == "left" else env.world.wrist
                    gripper = next(l for l in d.arm.links if l.name == "gripper_link")
                    pose = (
                        gripper.entity.pose.inv() * camera.global_pose
                    ).to_transformation_matrix()
                    board = wrist_board_pose(m).to_transformation_matrix()
                    self.assertLessEqual(m.pupil_mm, m.barrel_mm)
                    np.testing.assert_allclose(
                        pose[:3, :3] @ OPTICAL, board[:3, :3] @ OPT, atol=2e-5
                    )
                    np.testing.assert_allclose(
                        pose[:3, 3],
                        board[:3, 3] + board[:3, 0] * m.pupil_mm / 1000,
                        atol=2e-6,
                    )
            finally:
                env.close()

    def test_synthetic(self):
        from scripts.unified.synthetic import exercise

        result = exercise()
        self.assertLess(result["median_px"], 0.15)
        self.assertLess(abs(result["recovered"][-1] - 0.45), 0.01)

    def test_anchor(self):
        from scripts.unified.archive import stable

        p = np.zeros((7, 3))
        R = np.tile(np.eye(3), (7, 1, 1))
        self.assertEqual(stable(p, R, np.ones(7, bool)).sum(), 3)
        p[3, 0] = 2
        self.assertFalse(stable(p, R, np.ones(7, bool)).any())
        self.assertFalse(stable(p, R, np.arange(7) % 2 == 0).any())

    def test_distance(self):
        from scripts.unified.contact import distance

        tri = np.array([[[0.0, 0.0, 0.0], [1, 0, 0], [0, 1, 0]]])
        self.assertAlmostEqual(distance(np.array([0.2, 0.3, 2]), tri), 2)
        self.assertAlmostEqual(distance(np.array([2, 0, 0]), tri), 1)
