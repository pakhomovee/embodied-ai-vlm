"""Camera fit consistency and held-out benchmark invariants."""

import hashlib
import json
import unittest

import numpy as np

from scripts.geometry_fit import PROFILE, c, fk, model, replay, top
from scripts.geometry_samples import ROOT
from so101.data.supervision import project
from so101.simulator.front import rebase_rays
from so101.simulator.image_stages import image_stages
from so101.simulator.ta_placement import table_points
from so101.simulator.wrist import OPTICAL


class GeometryTests(unittest.TestCase):
    def test_isolated_stages(self):
        image = np.zeros((480, 640, 3), np.uint8)
        image[:, :, 0] = 50

        def prepare(role, bgr, task):
            self.assertEqual((role, task), ("front", "sort"))
            self.assertEqual(bgr[0, 0, 2], 50)
            bgr[:, :, 0] = 100
            return bgr

        stages = image_stages({"front": image}, prepare_bgr=prepare, task="sort")
        self.assertEqual(stages.policy_input["front"].shape, (3, 144, 192))
        np.testing.assert_array_equal(
            stages.policy_input["front"][:, 0, 0], [50, 0, 100]
        )
        np.testing.assert_array_equal(image, stages.raw_camera["front"])
        self.assertEqual(image[0, 0, 2], 0)

    def test_forward_pose(self):
        for side in ("left", "right"):
            m = model("sort", side)
            q = np.array(
                [
                    [5.0, -83.0, 90.0, 68.0, 2.0, 25.0],
                    [10.0, -35.0, 64.0, 30.0, 18.0, 30.0],
                ]
            )
            p, R = fk(q, side, m)
            for i, angles in enumerate(q):
                pos, rot = c.gripper_pose(angles, side, m)
                np.testing.assert_allclose(p[i], pos)
                np.testing.assert_allclose(R[i], rot)

    def test_projection(self):
        for task, ep in [("sort", 43), ("sort", 68), ("lift", 8), ("stack", 13)]:
            p, axes, K, D, r = top(task, ep < 49)
            env = replay.replay_env(task, ep, PROFILE, geometry=True)
            try:
                shift = np.asarray(env.station.cameras.front_viewpoint_delta_m)
                uv = np.array(
                    [[50.0, 200.0], [320.0, 240.0], [500.0, 300.0], [580.0, 100.0]]
                )
                for z in (0.015, 0.12, 0.19):
                    xy = table_points(uv, env.station, z, rendered=True)
                    px = np.array(
                        [
                            project(
                                np.r_[point, z],
                                (p / 1000, axes @ OPTICAL.T),
                                K,
                                D,
                                np.ones(2),
                                r,
                                shift,
                            )
                            for point in xy
                        ]
                    )
                    np.testing.assert_allclose(px, uv, atol=0.02)
                env.station.cameras.front_viewpoint_delta_m = None
                old = table_points(uv, env.station, 0.015, rendered=True)
                env.station.cameras.front_viewpoint_delta_m = shift.tolist()
                np.testing.assert_allclose(
                    old, table_points(uv, env.station, 0.015, rendered=True), atol=1e-6
                )
            finally:
                env.close()
        with self.assertRaises(ValueError):
            rebase_rays(np.zeros((1, 2)), np.eye(3), 0.4, [0, 0, -0.41])

    def test_benchmark(self):
        base = ROOT / "experiments/records/camera-diagnostic"
        a = json.loads((base / "geometry.json").read_text())
        for label in ("before", "after"):
            self.assertEqual(
                hashlib.sha256(
                    (base / f"geometry-{label}.csv").read_bytes()
                ).hexdigest(),
                a[label + "_sha256"],
            )
        self.assertEqual(len(a["outcomes"]), 50)
        for group in ("lift_right", "stack_right", "sort_left", "sort_right"):
            item = a["fit"][group]
            self.assertLess(item["after"]["board"][0], item["before"]["board"][0])

    def test_raster_matches_labels(self):
        env = replay.replay_env("sort", 43, PROFILE, geometry=True)
        try:
            _path, _ = replay.initialize(env, replay.cases(PROFILE)["sort", 43])
            cam = env.world.front
            p, R, K, D, r = top("sort", True)
            shift = np.array(env.station.cameras.front_viewpoint_delta_m)
            np.testing.assert_allclose(cam.global_pose.p, p / 1000 + shift, atol=1e-6)
            cam_k = cam.get_intrinsic_matrix()
            for u, v in [(140, 180), (420, 305), (550, 170)]:
                ray = (env.world.front_map[v, u] - cam_k[:2, 2]) / cam_k.diagonal()[:2]
                pt = cam.global_pose.p + R @ np.r_[ray, 1.0] * 0.16
                uv = project(pt, (p / 1000, R @ OPTICAL.T), K, D, np.ones(2), r, shift)
                np.testing.assert_allclose(uv, [u, v], atol=0.03)
            stages = env.inspect_images()
            self.assertEqual(
                set(stages.policy_input), {"front", "left_wrist", "right_wrist"}
            )
            for k in stages.raw_camera:
                np.testing.assert_array_equal(
                    stages.raw_camera[k], stages.console_image[k]
                )
        finally:
            env.close()
