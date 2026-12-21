import unittest

import numpy as np

from scripts.mount_fit.fit import OPT
from scripts.paired_arm.common import PROFILE, base, replay
from so101.simulator.cameras import wrist_board_pose
from so101.simulator.wrist import OPTICAL


class RigidMountTests(unittest.TestCase):
    def test_conflict(self):
        with self.assertRaises(ValueError):
            replay.replay_env("sort", 1, PROFILE, mount_fit=True, wrist_fit=True)

    def test_cam(self):
        for task in ["sort", "lift", "stack"]:
            env = replay.replay_env(task, 3, PROFILE, mount_fit=True)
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
