"""Integration checks for the photo-matched follower in SAPIEN."""

import unittest

import numpy as np
import sapien

from scripts.replay_ta_fixed import replay_env


class FollowerHardware(unittest.TestCase):
    def _sample(self, detailed):
        env = replay_env("lift", 0, "station_8491")
        try:
            env.station.cameras.high_fidelity = detailed
            env.capture_images = False
            env.reset(seed=0)
            world = env.world
            arm = world.right
            contacts = [(link.name, len(link.get_collision_shapes()), link.mass)
                        for link in arm.links]
            trajectory = [arm.qpos.copy()]
            for joint, angle in zip(arm.active_joints, [0, -0.95, 1, 1.3, 0.21, 0.6], strict=True):
                joint.set_drive_target(angle)
            for _ in range(60):
                world.scene.step()
                trajectory.append(arm.qpos.copy())
            if detailed:
                for follower in (world.left, world.right):
                    for link in follower.links:
                        if link.name not in ("base_link", "moving_jaw_so101_v1_link"):
                            continue
                        bodies = [c for c in link.entity.components
                                  if isinstance(c, sapien.render.RenderBodyComponent)]
                        self.assertGreater(len(bodies), 1)
                        for shape in bodies[-1].render_shapes:
                            for part in shape.parts:
                                self.assertTrue(np.isfinite(part.vertices).all())
                                self.assertTrue(np.isfinite(part.get_vertex_normal()).all())
                for frame in world.images(dual_arm=True).values():
                    self.assertGreater(frame.std(), 5)
            return contacts, np.array(trajectory)
        finally:
            env.close()

    def test_detail_preserves_physics(self):
        contacts, motion = self._sample(False)
        detailed_contacts, detailed_motion = self._sample(True)
        self.assertEqual(contacts, detailed_contacts)
        self.assertGreater(np.linalg.norm(motion[-1] - motion[0]), 0.1)
        np.testing.assert_allclose(motion, detailed_motion, atol=1e-6)
