import unittest
from unittest.mock import Mock

import cv2
import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.check_station_views import fov
from scripts.map_wrist_reference import mesh
from scripts.measure_walkthrough_geometry import rectangle_spacing


class StationViews(unittest.TestCase):
    def test_pcb_mesh_and_texture(self):
        obj = replay.ROOT / "assets/stations/wrist-board.obj"
        self.assertEqual(obj.read_text().splitlines(), list(mesh()))
        photo = cv2.imread(str(obj.with_name("wrist-reference.jpg")))
        self.assertEqual(photo.shape, (1707, 1280, 3))
        uv = np.array(
            [line.split()[1:] for line in mesh() if line.startswith("vt ")], float
        )
        pixels = (uv * [1, -1] + [0, 1]) * [1280, 1707]
        self.assertTrue(((pixels >= [349, 496]) & (pixels <= [730, 851])).all())

    def test_fov_uses_final_ray_map(self):
        camera = Mock(width=641, height=481)
        camera.get_intrinsic_matrix.return_value = np.array(
            [[320, 0, 320], [0, 240, 240], [0, 0, 1]]
        )
        np.testing.assert_allclose(fov(camera), [90, 90])
        pixels = np.indices((481, 641))[::-1].transpose(1, 2, 0)
        np.testing.assert_allclose(
            fov(camera, pixels * 0.5 + [160, 120]), np.degrees(2 * np.arctan(0.5))
        )

    def test_rectangle_with_oblique_phone(self):
        k = np.array([[1120.0, 0, 360], [0, 1120, 640], [0, 0, 1]])
        d = np.array([0.04, 0, 0, 0])
        points = np.float64([[0, 0, 0], [182, 0, 0], [182, 174, 0], [0, 174, 0]])
        pixels = cv2.projectPoints(
            points, np.array([0.4, 0.15, 0.5]), np.array([-90.0, -80.0, 440.0]), k, d
        )[0]
        self.assertAlmostEqual(rectangle_spacing(k, d, pixels, 182), 174, places=3)

    def test_fixed_mount_preserves_task_settings(self):
        for profile in replay.WALKTHROUGHS:
            ref = replay.replay_env("sort", 43, profile)
            try:
                for task in ("lift", "stack"):
                    base = replay.replay_env(task, 0, profile)
                    fixed = replay.replay_env(task, 0, profile, fixed_wrists=True)
                    try:
                        self.assertEqual(fixed.station.cameras, base.station.cameras)
                        for side in ("left", "right"):
                            actual = fixed.station.arm.ta[side]
                            self.assertEqual(
                                actual.near_sigma_px,
                                base.station.arm.ta[side].near_sigma_px,
                            )
                            for key in (
                                "wrist_focal_px",
                                "wrist_delta_optical_rotvec_deg",
                                "wrist_delta_gripper_mm",
                                "optical_rotvec_deg",
                            ):
                                self.assertEqual(
                                    actual[key], ref.station.arm.ta[side][key]
                                )
                    finally:
                        base.close()
                        fixed.close()
            finally:
                ref.close()

    def test_top_alignment_leaves_wrist_and_height_alone(self):
        for profile in replay.WALKTHROUGHS:
            for task, ep in [("lift", 0), ("stack", 13), ("sort", 43), ("sort", 68)]:
                current = replay.replay_env(task, ep, profile)
                original = replay.replay_env(task, ep, profile, archive_top=True)
                try:
                    a, b = current.station.cameras, original.station.cameras
                    self.assertEqual(current.station.arm, original.station.arm)
                    self.assertEqual(a.front_height_m, b.front_height_m)
                    self.assertEqual(a.front_orientation_wxyz, b.front_orientation_wxyz)
                    self.assertEqual(a.distortion, b.distortion)
                    delta = np.hypot(
                        a.front_from_near_m - b.front_from_near_m,
                        a.front_from_left_m - b.front_from_left_m,
                    )
                    self.assertTrue(0.001 < delta < 0.0016)
                finally:
                    current.close()
                    original.close()

    def test_table_projection_matches_rendered_edges(self):
        from so101.data.supervision import rotation
        from so101.simulator.front import sensor_pixel
        from so101.simulator.ta_placement import table_points
        from so101.simulator.wrist import OPTICAL

        env = replay.replay_env("sort", 43, "station_8490")
        try:
            s = env.station
            c = s.cameras
            k = np.array([[c.fx_px, 0, c.cx_px], [0, c.fy_px, c.cy_px], [0, 0, 1.0]])
            d = np.array(c.distortion)
            pixels = np.array([[0, 0], [639, 479], [320, 240], [5, 390]], float)
            plane = table_points(pixels, s, 0.015, rendered=True)
            xyz = np.column_stack((plane, np.full(len(plane), 0.015)))
            pos = [
                c.front_from_near_m,
                s.layout.working_width_m - c.front_from_left_m,
                c.front_height_m,
            ]
            rays = (xyz - pos) @ (rotation(c.front_orientation_wxyz) @ OPTICAL)
            back = [
                sensor_pixel(r[:2] / r[2], k, d, c.front_edge_radius_px) for r in rays
            ]
            np.testing.assert_allclose(back, pixels, atol=0.002)
            observed = table_points(k[:2, 2], s, 0.015)
            simulated = table_points(k[:2, 2], s, 0.015, rendered=True)
            np.testing.assert_allclose(observed, simulated, atol=1e-8)
        finally:
            env.close()

    def test_policy_render_uses_same_rays_and_native_output(self):
        from so101.simulator.front import source_pixels

        env = replay.replay_env("sort", 43, "station_8490")
        try:
            env.reset(seed=3)
            world = env.world
            c = env.station.cameras
            self.assertEqual((world.front.width, world.front.height), (1280, 960))
            k = world.front.get_intrinsic_matrix()
            rays = (world.front_map - k[:2, 2]) / k.diagonal()[:2]
            grid = (
                np.indices((480, 640), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
            )
            native = np.array(
                [[c.fx_px, 0, c.cx_px], [0, c.fy_px, c.cy_px], [0, 0, 1.0]]
            )
            expected = source_pixels(
                grid, native, np.array(c.distortion), c.front_edge_radius_px
            )
            np.testing.assert_allclose(rays, expected, atol=2e-5)
            self.assertTrue(
                (world.front_map >= 0).all() and (world.front_map < [1280, 960]).all()
            )
            poses = [arm.qpos.copy() for arm in (world.left, world.right)]
            images = world.images(dual_arm=True)
            self.assertEqual(set(images), {"front", "left_wrist", "right_wrist"})
            for frame in images.values():
                self.assertEqual(frame.shape, (480, 640, 3))
                self.assertEqual(frame.dtype, np.uint8)
                self.assertGreater(frame.std(), 5)
            for pose, arm in zip(poses, (world.left, world.right), strict=True):
                np.testing.assert_array_equal(pose, arm.qpos)
        finally:
            env.close()

    def test_visual_tape_width_keeps_original_centers(self):
        from scripts.station_tape_mesh import mesh, strip_axis
        from so101.simulator.setup import default_station

        layout = default_station().layout
        centers = layout.rail_centers
        x, _ = strip_axis(
            0, layout.working_width_m, centers, layout.tape_width_m, 0.0165
        )
        limits = x[1:-1].reshape(-1, 2)
        np.testing.assert_allclose(limits.mean(axis=1), centers)
        np.testing.assert_allclose(limits[:, 1] - limits[:, 0], 0.0165)
        obj = replay.ROOT / "assets/stations/table-visual.obj"
        self.assertEqual(obj.read_text().splitlines(), list(mesh(layout)))
