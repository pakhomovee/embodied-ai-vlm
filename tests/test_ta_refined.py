"""Reproduce the TA session profiles without the demo videos or a policy."""

import csv
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.view_ta import Camera
from so101.config import compose_run
from so101.data.supervision import wrist_chain, wrist_pose
from so101.simulator.setup import station_from
from so101.simulator.sort_env import SortEnv
from so101.simulator.stack_env import StackEnv
from so101.simulator.wrist import focus_by_depth


def refined(task, *overrides):
    return compose_run(task + "_env", ["setup=ta_refined", *overrides])


class SessionTests(unittest.TestCase):
    def test_free_camera_and_orbit(self):
        cam = Camera(refined("sort").operator_view, overview=True)
        home = cam.pose().to_transformation_matrix()
        cam.move("w")
        moved = cam.pose().to_transformation_matrix()
        np.testing.assert_allclose(
            moved[:3, 3] - home[:3, 3], 0.035 * home[:3, 0], atol=1e-6
        )
        cam.mouse(cv2.EVENT_LBUTTONDOWN, 0, 0, cv2.EVENT_FLAG_LBUTTON, None)
        cam.mouse(cv2.EVENT_MOUSEMOVE, 40, 20, cv2.EVENT_FLAG_LBUTTON, None)
        np.testing.assert_allclose(cam.pose().p, moved[:3, 3], atol=1e-6)
        self.assertFalse(
            np.allclose(cam.pose().to_transformation_matrix()[:3, :3], home[:3, :3])
        )
        target = cam.target.copy()
        cam.mouse(
            cv2.EVENT_MOUSEMOVE,
            60,
            35,
            cv2.EVENT_FLAG_LBUTTON | cv2.EVENT_FLAG_SHIFTKEY,
            None,
        )
        np.testing.assert_allclose(cam.target, target)
        self.assertFalse(np.allclose(cam.pose().p, moved[:3, 3]))
        cam.move("r")
        np.testing.assert_allclose(cam.pose().to_transformation_matrix(), home)

    def test_isolation_and_scoring(self):
        for task in ("lift", "lift_hold", "stack", "sort"):
            fixed = compose_run(task + "_env", ["setup=ta_fixed"])
            cfg = refined(task)
            self.assertNotIn("response", fixed.setup.cameras)
            if task.startswith("lift"):
                self.assertEqual(cfg, fixed)
                continue
            station = station_from(cfg.setup)
            self.assertTrue(station.cameras.show_wrist_board)
            self.assertEqual(set(station.cameras.response), {"left", "right", "front"})
            self.assertEqual(station.arm.stiffness, 210 if task == "stack" else 80)
            self.assertEqual(station.arm.gripper_drive, fixed.setup.arm.gripper_drive)
            self.assertEqual(station.arm.jaw_material, fixed.setup.arm.jaw_material)
            self.assertEqual(cfg.setup.objects, fixed.setup.objects)
            self.assertEqual(cfg.setup.scene, fixed.setup.scene)
            for key in fixed:
                if key != "setup":
                    self.assertEqual(cfg[key], fixed[key], key)

    def test_both_sort_camera_sessions_share_physics(self):
        early = refined("sort", "setup.front_view=sort_A")
        late = refined("sort")
        self.assertEqual(early.setup.arm, late.setup.arm)
        self.assertEqual(early.setup.cameras.front_from_near_m, 0.26363)
        self.assertEqual(late.setup.cameras.front_from_near_m, 0.25793)

    def test_lens_defocus(self):
        settings = station_from(refined("stack").setup).cameras.response["right"]
        image = np.zeros((120, 161, 3), dtype=np.uint8)
        image[:, 80:] = 255

        def render(depth):
            z = np.full(image.shape[:2], depth, dtype=np.float32)
            return focus_by_depth(image, z, 6.625 / 4, settings)

        close, middle, far = [render(d) for d in (0.10, 0.16, 0.3)]
        self.assertEqual(close.shape, image.shape)
        self.assertEqual(close.dtype, np.uint8)
        self.assertGreater(close[0, 79, 0], middle[0, 79, 0])
        self.assertGreater(middle[0, 79, 0], far[0, 79, 0])
        np.testing.assert_array_equal(render(0.0), far)

    def test_replay_fixture(self):
        root = Path(__file__).resolve().parents[1] / "experiments/records"
        with (root / "ta-refined-replays.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        cases = {(row["task"], int(row["episode"])): row for row in rows}
        self.assertEqual(len(rows), 250)
        self.assertEqual(len(cases), 250)
        for task, expected in (("lift", 50), ("stack", 85), ("sort", 77)):
            self.assertEqual(
                sum(int(r["expected_pass"]) for r in rows if r["task"] == task),
                expected,
            )
        for task, count in (("lift", 50), ("stack", 100), ("sort", 100)):
            for i in range(count):
                row = cases[task, i]
                split = "held_out" if i % 5 == 3 else "fit"
                if task == "lift":
                    split = "regression"
                    self.assertEqual(row["baseline_pass"], row["expected_pass"])
                self.assertEqual(row["sample"], split)
        with (root / "ta-fixed-replays.csv").open() as stream:
            for old in csv.DictReader(stream):
                case = cases[old["task"], int(old["episode"])]
                self.assertEqual(old["expected_pass"], case["baseline_pass"])
                for key in old:
                    if key.endswith(("_m", "_rad")):
                        self.assertEqual(old[key], case[key])
        with (root / "ta-refined-metrics.csv").open() as stream:
            metrics = list(csv.DictReader(stream))
        self.assertEqual(len(metrics), 200)
        for row in metrics:
            case = cases[row["task"], int(row["episode"])]
            self.assertEqual(row["passed_ta_fixed"], case["baseline_pass"])
            self.assertEqual(row["passed_ta_refined"], case["expected_pass"])

    def check_render(self, cls, task, roles):
        config = refined(task)
        env = cls(config)
        try:
            obs, _ = env.reset(seed=17)
            self.assertEqual(set(obs["images"]), roles)
            for image in obs["images"].values():
                self.assertEqual(image.shape, (480, 640, 3))
                self.assertEqual(image.dtype, np.uint8)
                self.assertGreater(float(image.std()), 1)
            for side, drive in env.drives.items():
                q = obs["state"][side + "_arm"]
                camera = env.world.wrist if side == "right" else env.world.left_wrist
                chain = wrist_chain(config.setup.arm, side=side)
                p, r = wrist_pose(config.setup.layout, chain, q, side=side)
                pose = camera.global_pose.to_transformation_matrix()
                np.testing.assert_allclose(pose[:3], np.c_[r, p], atol=2e-6)
                cal = config.setup.arm.ta[side]
                self.assertAlmostEqual(
                    camera.get_intrinsic_matrix()[0, 0], cal.wrist_focal_px, delta=0.001
                )
                self.assertAlmostEqual(drive.limits[5][0], cal.lower_pct, places=4)
                np.testing.assert_allclose(
                    drive.model_angles(q), drive.arm.qpos[drive.indices], atol=1e-6
                )
        finally:
            env.close()

    def test_stack_render(self):
        self.check_render(StackEnv, "stack", {"front", "wrist"})

    def test_sort_render(self):
        self.check_render(SortEnv, "sort", {"front", "left_wrist", "right_wrist"})
