"""Independent checks of the offline camera measurement and release estimates."""

import importlib.util
import unittest

import cv2 as cv
import numpy as np

if importlib.util.find_spec("scipy"):
    from scipy.spatial.transform import Rotation

    from scripts.home_copy_tracking import (
        clearance,
        orientation_error,
        rotations,
        summarize,
    )
    from scripts.home_wrist_pose import (
        CORNERS,
        HALF,
        D,
        K,
        measure,
        project,
        projection_gradient,
        silhouette,
    )


@unittest.skipUnless(importlib.util.find_spec("scipy"), "analysis requires scipy")
class WristTests(unittest.TestCase):
    def test_projection_and_gradient(self):
        pts = np.array([[21.0, 12.0, 84.0], [-46.0, -19.0, 127.0], [0.0, 0.0, 145.0]])
        cv_points = cv.projectPoints(pts, np.zeros(3), np.zeros(3), K, D)[0][:, 0]
        np.testing.assert_allclose(project(pts), cv_points, atol=1e-8)
        normal = np.array([[0.6, 0.8], [-0.8, 0.6], [1.0, 0.0]])
        analytic = projection_gradient(pts, normal)
        step = 1e-4
        for col, direction in enumerate(np.eye(3)):
            diff = (
                project(pts + step * direction) - project(pts - step * direction)
            ) / (2 * step)
            np.testing.assert_allclose(
                analytic[:, col], np.sum(normal * diff, axis=1), atol=1e-7
            )

    def test_no_cube_or_clipped(self):
        im = np.zeros((480, 640, 3), np.uint8)
        self.assertIsNone(silhouette(im, "red"))
        im[100:200, :190, 2] = 200
        self.assertIsNone(silhouette(im, "red"))

    def test_symmetry_and_clearance(self):
        rotations_24 = Rotation.create_group("O").as_matrix()
        reference = np.repeat(np.eye(3)[None], 24, axis=0)
        np.testing.assert_allclose(
            orientation_error(rotations_24, reference), 0, atol=2.0e-6
        )
        pose = np.array(
            [[0, 0, HALF, 30, 0, 0], [0, 0, HALF + 4, 90, 0, 0], [0, 0, HALF, 0, 45, 0]]
        )
        np.testing.assert_allclose(clearance(pose)[:2], [0.0, 4.0], atol=1.0e-7)
        self.assertLess(clearance(pose)[2], -5.0)

    def test_synthetic_silhouettes(self):
        # Independent renderer. Project a dense rounded box with OpenCV,
        # downsample, then blur. The estimator receives only camera and RGB.
        rng = np.random.default_rng(392)
        sphere = rng.standard_normal((440, 3))
        sphere *= 0.65 / np.linalg.norm(sphere, axis=1, keepdims=True)
        points = ((1 - 0.65 / HALF) * CORNERS[:, None] + sphere[None]).reshape(-1, 3)
        poses = np.array(
            [
                [0.0, 6.0, 15.0, -7.0, -4.0, 6.0],
                [15.0, 26.0, 32.0, 23.0, 5.0, 2.0],
                [4.0, 16.0, 28.0, 42.0, -2.0, 3.0],
                [-24.0, -6.0, 16.0, -38.0, 2.0, -6.0],
            ]
        )
        images = []
        cameras = []
        for p, tilt, depth in zip(
            poses,
            [154.0, 148.0, 145.0, 142.0],
            [100.0, 120.0, 110.0, 130.0],
            strict=True,
        ):
            camera = np.eye(4)
            camera[:3, :3] = Rotation.from_euler("X", tilt, degrees=True).as_matrix()
            camera[:3, 3] = p[:3] - camera[:3, 2] * depth
            cameras.append(camera)
            rot = Rotation.from_euler("ZYX", p[3:], degrees=True).as_matrix()
            xyz = (points @ rot.T + p[:3] - camera[:3, 3]) @ camera[:3, :3]
            uv = cv.projectPoints(xyz, np.zeros(3), np.zeros(3), K, D)[0][:, 0]
            hull = cv.convexHull(np.int32(np.round((uv + 0.5) * 3 - 0.5)))
            im = np.full((1440, 1920, 3), 180, np.uint8)
            cv.fillConvexPoly(im, hull, (30, 32, 184))
            images.append(
                cv.GaussianBlur(
                    cv.resize(im, (640, 480), interpolation=cv.INTER_AREA), (7, 7), 1.2
                )
            )
        masks = [silhouette(im, "red") for im in images]
        estimated, error, evidence, _ = measure(images, np.stack(cameras), masks)
        self.assertLess(np.max(error), 2.0)
        self.assertGreater(np.min(evidence), 28.0)
        self.assertLess(
            np.max(np.linalg.norm(poses[:, :3] - estimated[:, :3], axis=1)), 1.6
        )
        self.assertLess(
            np.max(orientation_error(rotations(poses), rotations(estimated))), 2.0
        )

    def test_release_uses_paired_frames(self):
        time = np.arange(0.0, 3.0, 1 / 30.0)
        poses = np.zeros((len(time), 6))
        poses[:, 2] = HALF + 3.5  # constant camera height error
        poses[time < 2.0, 2] += 5.0
        poses[:, 3] = np.where(time < 2.0, 44.0, -44.0)
        observed = {
            "pose": poses,
            "t": time,
            "camera": np.tile(np.eye(4), (len(time), 1, 1)),
            "closed": np.array([[1.0, 2.0]]),
            "valid": np.ones(len(time), bool),
        }
        sim = {**observed, "pose": poses.copy(), "valid": observed["valid"].copy()}
        sim["pose"][:, 2] -= 3.5
        sim["pose"][:, 3] = 44.0
        paired = summarize(observed, sim)
        self.assertAlmostEqual(paired["wrist"]["gap_before_opening_mm"], 5.0)
        self.assertAlmostEqual(paired["wrist"]["yaw_change_deg"], 2.0)
        self.assertAlmostEqual(paired["replay"]["yaw_change_deg"], 0.0)
        self.assertAlmostEqual(paired["after"]["mean_mm"], 3.5)
        self.assertAlmostEqual(paired["after"]["mean_deg"], 2.0)
        sim["valid"][time > 2.0] = False
        missing = summarize(observed, sim)
        self.assertNotIn("wrist", missing)
        self.assertEqual(missing["after"], {"frames": 0})
