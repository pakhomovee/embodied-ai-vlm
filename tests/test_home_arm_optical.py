"""Offline checks with a simulated home wrist and known joint corrections."""

import unittest
from unittest.mock import patch

import cv2 as cv
import numpy as np

from console.mt06_b import home_arm as arm


def samples(cfg, truth):
    k = np.array(cfg["lens"]["K"])
    d = np.array(cfg["lens"]["D"])
    xyz = np.c_[arm.c.checker_xy(21.12, "right") - [0, 119], np.zeros(54)]
    rows = []
    for angles in [
        [0, -40, 40, 80, 0],
        [-8, -30, 45, 65, 4],
        [8, -55, 55, 80, -6],
        [0, -65, 65, 75, 0],
        [4, -25, 25, 90, 10],
        [-5, -15, 25, 60, 0],
        [5, -45, 37, 85, 5],
        [-3, -50, 60, 62, 0],
        [4, -28, 38, 77, -4],
    ]:
        q = np.array(angles) - np.r_[truth, 0]
        t = arm.camera(q, truth, cfg)
        frame = np.full((480, 640, 3), 235, np.uint8)
        for i, j in np.ndindex(10, 7):
            if (i + j) % 2 == 0:
                xy = (
                    np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) + [i - 5, j - 3.5]
                ) * 21.12 + [250, 2]
                uv = arm.geo.project(t, np.c_[xy, np.zeros(4)], k, d)
                cv.fillConvexPoly(
                    frame,
                    np.rint(uv * 16).astype(np.int32),
                    (15, 15, 15),
                    lineType=cv.LINE_AA,
                    shift=4,
                )
        row, _ = arm.match(frame, q, xyz, cfg)
        rows.append(row)
    return rows


class TestHomeComparison(unittest.TestCase):
    def test_fit(self):
        cfg = arm.settings()
        truth = np.array(cfg["manual_deg"]) + [0.35, -0.65, 1.15, -0.5]
        rows = samples(cfg, truth)
        report = arm.report(rows, cfg)
        np.testing.assert_allclose(arm.validated_angles(report), truth, atol=0.25)
        self.assertLess(report["mean_pose_rms_mm"][1], report["mean_pose_rms_mm"][0])
        with self.assertRaises(ValueError):
            arm.report([rows[0]] * 9, cfg)

    def test_partial_rest_only(self):
        f = arm.front.Front("home", "lift")
        xyz = np.c_[arm.c.checker_xy(21.12, "right"), np.zeros(54)]
        uv = f.project(xyz, f.prior)
        with patch.object(
            arm.c, "fit_checker", return_value=(f.prior, {"visible_corners": 42})
        ):
            with self.assertRaisesRegex(ValueError, "entire grid"):
                arm.check_board(uv, None, 96)
            self.assertEqual(
                arm.check_board(uv, None, 96, resting=True)["visible_corners"], 42
            )
            with self.assertRaisesRegex(ValueError, "Reference mismatch"):
                arm.check_board(uv + [5.0, 0.0], None, 96, resting=True)

    def test_drift(self):
        with self.assertRaises(ValueError):
            arm.stable([[2000] * 6, [2005] * 6], {})
