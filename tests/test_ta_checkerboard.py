"""Exercise the supplied A4 PDF with the TA camera convention, without hardware."""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from console.mt06_b import calibrate as c


class CheckerboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Read the printed PDF itself when Poppler is available. Else render
        # the same ideal pattern so CI still exercises the calibration path.
        if shutil.which("pdftoppm"):
            pdf = Path(c.__file__).with_name("target.pdf")
            raw = subprocess.check_output(["pdftoppm", "-singlefile", "-gray", "-r", "127", str(pdf)])
            cls.page = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            assert np.max(np.abs(np.array(cls.page.shape) - [1050, 1485])) <= 1
        else:
            cls.page = np.full((1050, 1485), 255, np.uint8)
            for y, x in np.ndindex(7, 10):
                if (x + y) % 2 == 0:
                    cls.page[140+110*y:250+110*y, 192+110*x:302+110*x] = 0

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.pose = c.reference_pose("single")
        self.pose[:3] += [2, -8, 4]
        self.center = np.array([250., 121.])
        self.offset = np.array([6., -4.])
        self.yaw = .045
        self.rotation = np.array([[np.cos(self.yaw), -np.sin(self.yaw)],
                                  [np.sin(self.yaw), np.cos(self.yaw)]])
        self.pixels = np.indices((480, 640))[::-1].reshape(2, -1).T
        self.xy = c.intersect(c.rays(self.pixels), self.pose)
        x, y = np.abs(self.xy - self.center).T
        tape = (x < 100) & (y < 101) & ((x > 82) | (y > 83))
        gray = np.where(tape.reshape(480, 640), 25, 210).astype(np.uint8)
        self.empty = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        self.printed = self.render(self.xy)
        self.printed[:125] = 125  # The arm can hide the nearest row.
        self.reference = self.capture(self.empty, SO101_SQUARE="right")
        self.settings = {"SO101_CHECKER_MM": "97", "SO101_SQUARE_REFERENCE": str(self.reference)}

    def render(self, xy, wrist=False):
        local = (xy - self.center - self.offset) @ self.rotation
        page = local * [5 / .97, -5 / .97] + [742.5, 525.]
        gray = cv2.remap(self.page, page.reshape(480, 640, 2).astype(np.float32),
                         None, cv2.INTER_LINEAR, borderValue=195)
        if wrist:
            gray[:, :95] = 20
        gray = cv2.GaussianBlur(gray, (15, 15), 2.5 if wrist else .75)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    def capture(self, front, **env):
        previous = set(self.root.iterdir())
        with patch.dict(os.environ, {"SO101_CALIB_DIR": str(self.root), **env}, clear=True):
            policy = c.DummyPolicy(c.DummyPolicyConfig())
            home = np.array(c.HOMES["lift"][0], np.float32)
            result = policy.get_action({"state": {"right_arm": home}, "prompt": "lift the cube",
                                        "images": {"front": front, "wrist": front}})
            np.testing.assert_array_equal(result, home)
        folder, = set(self.root.iterdir()) - previous
        return folder

    def test_offset_yaw_and_export(self):
        run = self.capture(self.printed, SO101_SCAN="right", **self.settings)
        data, pose = c.load_pose(run)
        fit = data["checker_fit"]
        np.testing.assert_allclose(fit["board_offset_mm"], self.offset, atol=1)
        self.assertAlmostEqual(fit["board_yaw_deg"], np.degrees(self.yaw), delta=.5)
        self.assertAlmostEqual(fit["square_mm"], 21.34)
        self.assertLess(fit["p95_mm"], 1)
        visible = c.GRID[[0, 1, 4, 5]]
        np.testing.assert_allclose(c.project(visible, pose), c.project(visible, self.pose), atol=2)
        model = c.wrist_model("lift", "right", np.array([.5, -1., .4, .65, 1., -2., 1., -.7, 1.2, -.5, 17.]))
        for i, q in enumerate(c.VIEWS, 1):
            folder = run / f"pose-{i:02d}"
            folder.mkdir()
            c.save_json(folder / "state.json", {"side": "right", "measured": [[*q, 22.41]]})
            c.save_rgb(folder / "front.png", self.printed)
            p, axes = c.wrist_pose(q, "right", model)
            world = np.c_[(self.pixels - [320, 240]) / model["wrist_focal_px"],
                          np.ones(len(self.pixels))] @ axes.T
            xy = p[:2] - p[2] * world[:, :2] / world[:, 2:]
            c.save_rgb(folder / "wrist.png", self.render(xy, wrist=True))
        c.fit_wrist(run)
        profile = self.root / "aligned.npz"
        c.export_policy(run, [run], profile)
        self.assertIn("right", c.Alignment(profile).wrists)
        c.save_rgb(run / "pose-01/front.png", self.empty)
        with self.assertRaisesRegex(ValueError, "moved or obscured"):
            c.fit_wrist(run)

    def test_invalid_inputs(self):
        with self.assertRaisesRegex(ValueError, "100 mm"):
            self.capture(self.printed, SO101_SQUARE_REFERENCE=str(self.reference), SO101_CHECKER_MM="140")
        with self.assertRaisesRegex(ValueError, "together"):
            self.capture(self.printed, SO101_CHECKER_MM="97")
        with self.assertRaisesRegex(RuntimeError, "checkerboard"):
            self.capture(self.empty, **self.settings)
        with self.assertRaises(ValueError):
            c.fit_checker(self.render(2*(self.center + self.offset) - self.xy), self.pose, "right", 97)
        with self.assertRaisesRegex(ValueError, "inside edges"):
            c.square_edges(np.full_like(self.empty, 255), self.pose, "right")
        self.assertIsNone(c.wrist_checker(np.full_like(self.empty, 127), c.VIEWS[0], "lift", "right",
                                          {"side": "right", "board_center_mm": [250, 121],
                                           "board_rotation": np.eye(2), "square_mm": 22}))

    def test_stationary_export(self):
        run = self.capture(self.printed, **self.settings)
        profile = self.root / "front.npz"
        c.export_policy(run, [], profile)
        self.assertEqual(c.Alignment(profile).wrists, {})
        self.assertTrue((run / "square_overlay.png").exists())
        self.assertEqual(json.loads((run / "calibration.json").read_text())["front_source"], "checker")

    def test_ta_arm_launcher(self):
        from console.mt06_b import ta_arm
        import sys

        scripts = ta_arm.console_path().parent
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            from policy_adapter import PolicyFileAdapter

        def console(cmd, env, check):
            self.assertTrue(check)
            self.assertIn("--no-normalized", cmd)
            with patch.dict(os.environ, env, clear=True):
                adapter = PolicyFileAdapter(Path(cmd[2]))
                adapter.reset("lift")
                home = np.array(c.HOMES["lift"][0], np.float32)
                front = self.empty if "SO101_SQUARE" in env else self.printed
                obs = {"state": {"right_arm": home}, "task": {"prompt": "lift the cube"},
                       "images": {"front": front, "wrist": front}}
                np.testing.assert_array_equal(adapter.get_action(obs), home)
                if "SO101_SCAN" in env:
                    self.assertNotIn("--operation", cmd)
                    self.assertEqual(env["SO101_SCAN"], "right")
                    self.assertIsNotNone(adapter.policy.scan)
                else:
                    self.assertEqual(cmd[-2:], ["--operation", "check"])
                    self.assertIsNone(adapter.policy.scan)

        answers = ["", "", "", "/dev/ttyACM0", "test", "y", "y", "y", "y", "y"]
        with (patch.dict(os.environ, {"SO101_CALIB_DIR": str(self.root), "SO101_SCAN": "left"}),
              patch("builtins.input", side_effect=answers),
              patch.object(subprocess, "run", side_effect=console) as calls):
            with patch.object(sys, "argv", ["ta_arm.py", "--position", "--bar-mm", "97"]):
                ta_arm.main()
            with (patch.object(sys, "argv", ["ta_arm.py", "--auto"]),
                  self.assertRaisesRegex(ValueError, "No complete scan")):
                ta_arm.main()
            self.assertEqual(calls.call_count, 3)
