"""One physical fit reused across task-specific virtual cameras. No device I/O."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from console.mt06_b import calibrate as c
from console.mt06_b import home_arm, roll_fit
from scripts.mt01_home_ta import home_fit_angles


class StationTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.profile = self.root / "station.npz"
        self.img = np.zeros((480, 640, 3), np.uint8)

    def test_home_export(self):
        cfg = home_arm.settings()
        cfg.update(board_pixels=[], bar_mm=96)
        c.save_json(self.root / "settings.json", cfg)
        c.save_rgb(self.root / "final.png", self.img)
        angles = np.array(cfg["manual_deg"]) + [0.1, -0.2, 0.3, -0.4]
        report = dict(
            joints=c.JOINTS[:4],
            manual_deg=cfg["manual_deg"],
            fitted_deg=angles.tolist(),
            improves_held_out_mean=True,
            span_deg=[15] * 4,
            per_pose_rms_mm=[[5.0, 2.0]] * 12,
        )
        c.save_json(self.root / "comparison.json", report)
        cam = home_arm.front.Front("home", "lift")
        folder = self.root / "board-1"
        folder.mkdir()
        c.save_json(
            folder / "home_calibration.json",
            dict(
                setup="home",
                size=[1280, 720],
                camera_center_mm=(cam.prior[:3] - home_arm.front.HOME_ORIGIN).tolist(),
                world_to_cv_rotation=c.rotation(cam.prior).tolist(),
                raw_K=cam.K.tolist(),
                distortion=cam.D.tolist(),
            ),
        )
        with patch.object(home_arm, "check_board"):
            home_arm.export_station(self.root, self.profile)
        alignment = c.Alignment(self.profile)
        np.testing.assert_allclose(home_fit_angles(self.profile), angles)
        np.testing.assert_allclose(alignment.fitted_angles(("right_arm",))[0], angles)
        for task in ("lift", "stack"):
            images = alignment.apply(
                task, {"wrist": self.img, "front": self.img}, {"right_arm": c.VIEWS[3]}
            )
            self.assertEqual(images["wrist"].shape, self.img.shape)
        with self.assertRaises(ValueError):
            alignment.fitted_angles(("left_arm", "right_arm"))
        with self.assertRaises(ValueError):
            alignment.apply("sort", {}, {})

    def test_front_roll_no_edges_and_known_angle(self):
        q = np.r_[c.VIEWS[1], 22.0]
        model = c.wrist_model("sort", "right", np.zeros(11))

        def project(xyz):
            return c.project(xyz, c.reference_pose("sort_B"))

        with self.assertRaisesRegex(ValueError, "No edges"):
            roll_fit.estimate(self.img, q, "right", model, project)
        for pts in next(roll_fit.outlines(q, "right", model, project, [6.0])):
            cv.fillConvexPoly(
                self.img, cv.convexHull(np.rint(pts).astype(np.int32)), (200, 200, 200)
            )
        row, _ = roll_fit.estimate(self.img, q, "right", model, project)
        self.assertAlmostEqual(row["candidate_deg"], 6.0, delta=1)
        self.assertFalse(row["excluded"])
        c.save_rgb(self.root / "front.png", self.img)
        r = roll_fit.analyze(
            [(str(i), q.tolist(), self.root / "front.png") for i in range(3)],
            "right",
            model,
            project,
            self.root / "diag",
        )
        self.assertIsNone(r["estimate_deg"])
        self.assertFalse(r["applied"])
