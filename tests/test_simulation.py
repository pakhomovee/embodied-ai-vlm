import unittest
from pathlib import Path

import numpy as np
import sapien


URDF = (
    Path(__file__).resolve().parents[1]
    / "guidance/track1_details/track1_reference_scripts/assets/SO101/so101.urdf"
)


class SimulationSmokeTest(unittest.TestCase):
    def test_robot_physics_and_wrist_camera(self):
        scene = sapien.Scene()
        scene.add_ground(0)
        scene.set_ambient_light([0.5, 0.5, 0.5])
        loader = scene.create_urdf_loader()
        loader.fix_root_link = True
        robot = loader.load(str(URDF))
        self.assertEqual(robot.dof, 6)

        for _ in range(8):
            scene.step()
        self.assertTrue(np.isfinite(robot.get_qpos()).all())

        mount = next(link for link in robot.get_links() if "camera" in link.name)
        camera = scene.add_mounted_camera(
            "wrist", mount.entity, sapien.Pose(), 640, 480, np.deg2rad(50), 0.01, 100
        )
        scene.update_render()
        camera.take_picture()
        rgb = camera.get_picture("Color")[:, :, :3]
        self.assertEqual(rgb.shape, (480, 640, 3))
        self.assertTrue(np.isfinite(rgb).all())
        self.assertGreater(float(np.ptp(rgb)), 0.0)


if __name__ == "__main__":
    unittest.main()
