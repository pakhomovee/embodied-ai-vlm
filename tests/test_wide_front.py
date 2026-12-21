"""Offline 0.5x calibration with a known lens, low mount and registered sheet."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from console.mt06_b import home_arm as arm, wide_front as wide
from scripts import mt01_home_ta as runner
from scripts.align_iphone import project


class WideFront(unittest.TestCase):
    def test_low_mount_through_policy_projection(self):
        k = np.array([[590.0, 0, 644.0], [0, 588.0, 356.0], [0, 0, 1.0]])
        dist = np.array([-0.12, 0.04, 0.0, 0.0, 0.0])
        rng = np.random.default_rng(16)
        obj = wide.lens.POINTS
        views = []
        while len(views) < 20:
            rv = rng.uniform(-0.45, 0.45, 3)
            center = rng.uniform([-145, -75, 265], [145, 75, 435])
            tv = center - cv.Rodrigues(rv)[0] @ obj.mean(0)
            pixels = cv.projectPoints(obj, rv, tv, k, dist)[0][:, 0]
            if not wide.lens.quality(pixels, wide.SIZE):
                views.append(pixels + rng.normal(0, 0.04, pixels.shape))
        fit = wide.lens.solve(views, size=wide.SIZE, device=wide.DEVICE)
        np.testing.assert_allclose(fit["K"], k, atol=2)

        pose = arm.c.reference_pose("single")
        pose[2] = 400.0
        rot = arm.c.rotation(pose)

        def native(xy):
            pts = np.c_[xy, np.zeros(len(xy))]
            return cv.projectPoints(
                pts, cv.Rodrigues(rot)[0], -rot @ pose[:3], k, dist
            )[0][:, 0]

        corners = arm.c.square_corners("right")
        profile = wide.profile_from_tape(fit, native(corners))
        front = arm.front_camera({"front_profile": profile})
        np.testing.assert_allclose(front.prior[:3], pose[:3], atol=2)

        def polygon(image, xy, shade):
            cv.fillConvexPoly(
                image,
                np.rint(native(xy) * 16).astype(np.int32),
                (shade,) * 3,
                cv.LINE_AA,
                4,
            )

        center = arm.c.checker_center("right")
        empty = np.full((720, 1280, 3), 225, np.uint8)
        polygon(empty, (corners - center) * 1.24 + center, 15)
        polygon(empty, corners, 225)
        board = np.full_like(empty, 245)
        for i, j in np.ndindex(10, 7):
            if (i + j) % 2 == 0:
                xy = (
                    np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) + [i - 5, j - 3.5]
                ) * 21.12 + center
                polygon(board, xy, 15)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            before, flat = root / "empty", root / "board"
            before.mkdir()
            flat.mkdir()
            arm.front.uncovered(front, before, empty, "lift", "right")
            data, registered = arm.front.covered(
                front, flat, board, "lift", "right", 96, before
            )
            self.assertEqual(data["checker_fit"]["visible_corners"], 54)
            cfg = dict(board_folder=str(flat), front_profile=profile)
            arm.c.save_json(root / "settings.json", cfg)
            xyz = np.c_[arm.c.checker_world(data["checker_fit"]), np.zeros(54)]
            uv = front.project(xyz, registered)
            arm.check_board(uv, board, 96, cfg=cfg)
            cal = runner.pipeline_front_calibration(root / "settings.json")
            np.testing.assert_allclose(
                project(xyz - arm.front.HOME_ORIGIN, cal), uv, atol=0.01
            )

    def test_camera_only_selection_and_runner(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            camera_session = root / "wide"
            selected = root / "active-fit.json"
            arm.c.save_json(selected, {"report": "arm.json"})
            arm.c.save_json(root / "arm.json", {})
            with (
                patch.object(arm, "ACTIVE_FIT", selected),
                patch.object(arm, "validated_angles", return_value=np.zeros(4)),
                patch.object(wide, "register", return_value=camera_session),
                patch.object(sys, "argv", ["home", "--wide-front"]),
            ):
                arm.main()
            self.assertEqual(
                arm.read(selected),
                {"report": "arm.json", "front_session": str(camera_session)},
            )
            with (
                patch.object(arm, "ACTIVE_FIT", selected),
                patch.object(runner, "ROOT", root),
                patch.object(
                    runner, "pipeline_front_calibration", return_value={"wide": True}
                ) as camera,
                patch.object(
                    runner, "home_fit_angles", return_value=np.zeros(4)
                ) as angles,
                patch.object(runner.ta, "run_headless") as check,
                patch.object(sys, "argv", ["home", "--mt06", "--corrected", "--check"]),
            ):
                runner.main()
            camera.assert_called_once_with(camera_session / "settings.json")
            angles.assert_called_once_with(root / "arm.json")
            self.assertEqual(check.call_args.args[0].front_cal, {"wide": True})
