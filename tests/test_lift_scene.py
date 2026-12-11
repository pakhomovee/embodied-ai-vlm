import unittest

import numpy as np
import sapien

from so101.simulator.lift import LiftScene
from so101.simulator.setup import compose_run, station_from


class LiftLayoutTest(unittest.TestCase):
    def test_both_entry_points_compose_the_same_station(self):
        overrides = ["setup.layout.near_boundary_m=0.16", "setup.cameras.wrist_fovy_deg=55"]
        gallery = station_from(compose_run("gallery", overrides).setup)
        lift = station_from(compose_run("render_lift", overrides).setup)
        self.assertEqual(gallery, lift)
        self.assertAlmostEqual(lift.layout.right_zone[0][0], 0.178)
        scene = LiftScene(seed=3, station=lift)
        self.assertAlmostEqual(np.rad2deg(scene.wrist.fovy), 55, places=4)

    def test_overrides_reach_the_lift_actor_and_physics_clock(self):
        cfg = compose_run("render_lift", [
            "block=green_cube", "setup.objects.catalog.green_cube.size_cm=[2,4,3]",
            "setup.scene.physics_hz=120", "setup.cameras.rig.near_m=0.02",
        ])
        lift = LiftScene(run=cfg)
        self.assertEqual(lift.cube.name, "Green cube")
        body = lift.cube.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        np.testing.assert_allclose(body.get_collision_shapes()[0].half_size, [0.01, 0.02, 0.015])
        self.assertAlmostEqual(lift.scene.get_timestep(), 1 / 120)
        self.assertAlmostEqual(lift.wrist.near, 0.02)
        self.assertAlmostEqual(lift.front.near, 0.02)

    def test_figure_2_dimensions_on_built_scene(self):
        lift = LiftScene(seed=3)
        tabletop = lift.table.find_component_by_type(sapien.physx.PhysxRigidStaticComponent)
        bounds = tabletop.get_global_aabb_fast()
        np.testing.assert_allclose(bounds[:, :2], [[0, -0.6], [0.6, 0.6]], atol=1e-6)
        self.assertAlmostEqual(bounds[1, 2], 0, places=6)

        tape = lift.tape.find_component_by_type(sapien.render.RenderBodyComponent)
        strips = [(s.local_pose.p - s.half_size, s.local_pose.p + s.half_size)
                  for s in tape.render_shapes]
        rails = sorted((lo[1], hi[1], lo[0], hi[0]) for lo, hi in strips
                       if hi[0] - lo[0] > hi[1] - lo[1])
        divider, *zones = rails
        np.testing.assert_allclose(divider, [-0.018, 0, 0, 0.600], atol=1e-6)
        self.assertAlmostEqual(divider[0] - bounds[0, 1], 0.582, places=6)
        np.testing.assert_allclose([r[1]-r[0] for r in zones], 0.018, atol=1e-6)
        gaps = [b[0]-a[1] for a, b in zip(zones, zones[1:])]
        np.testing.assert_allclose(gaps, [0.166, 0.156, 0.166], atol=1e-6)
        np.testing.assert_allclose([zones[1][0], 0.600-zones[2][1]], 0.204, atol=1e-6)
        bars = sorted((lo[0], hi[0]) for lo, hi in strips if hi[1]-lo[1] > hi[0]-lo[0])
        np.testing.assert_allclose(bars, [[0.150, 0.168], [0.332, 0.350]], atol=1e-6)
        np.testing.assert_allclose(lift.front.entity.pose.p, [0.260, 0.284, 0.407], atol=1e-6)

        for arm, center in [(lift.right, 0.119), (lift.left, 0.481)]:
            # The base shell is the widest mesh in the fixed base link.
            base = next(link for link in arm.get_links() if link.name == "base_link")
            clouds = []
            for shape in base.get_collision_shapes():
                transform = (base.entity.pose * shape.local_pose).to_transformation_matrix()
                points = (shape.vertices * shape.scale) @ transform[:3, :3].T + transform[:3, 3]
                clouds.append(points)
            shell = max(clouds, key=lambda p: np.ptp(p[:, 1]))
            self.assertAlmostEqual((shell[:, 1].min()+shell[:, 1].max())/2, center, places=5)
            np.testing.assert_allclose(shell.min(axis=0)[[0, 2]], [0, 0], atol=0.0001)
            self.assertAlmostEqual(np.ptp(shell[:, 1]), 0.110925, places=5)

        for _ in range(24):
            lift.scene.step()
        cube = lift.cube.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        lo, hi = cube.get_global_aabb_fast()
        np.testing.assert_allclose(2 * cube.get_collision_shapes()[0].half_size, 0.030, atol=1e-6)
        self.assertTrue(bars[0][1] <= lo[0] < hi[0] <= bars[1][0])
        self.assertTrue(zones[0][1] <= lo[1] < hi[1] <= zones[1][0])
        self.assertAlmostEqual(lo[2], 0, places=4)
