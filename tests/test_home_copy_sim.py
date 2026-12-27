"""Home scene regressions, entirely offline. SAPIEN requires a Vulkan device."""

import unittest
from pathlib import Path

import cv2 as cv
import numpy as np
import sapien

from so101.simulator.home_copy import CONFIG, ROOT, HomeCopy, bonus, phone_pose


class HomeSceneTests(unittest.TestCase):
    def test_permanent_marks_only(self):
        image = cv.imread(str(ROOT / "assets/home_copy/table.png"), cv.IMREAD_GRAYSCALE)
        _, _, stats, _ = cv.connectedComponentsWithStats((image < 120).astype(np.uint8))
        marked = stats[1:][stats[1:, 4] > 100]
        self.assertEqual(len(marked), 7)
        self.assertEqual(sum(marked[:, 3] > 200), 2)
        self.assertFalse((ROOT / "assets/home_copy/table_pilot.png").exists())

    def test_grouping(self):
        from scripts.home_copy_validate import GROUPS, training_labels

        seen = []
        for group, test in GROUPS.items():
            train = training_labels(group)
            self.assertIn("1", train)
            self.assertFalse(set(test) & set(train))
            self.assertEqual("3a" in train, "3b" in train)
            seen.extend(test)
        self.assertCountEqual(seen, ["2", "3a", "3b", "4", "5"])

    def test_calibration_excludes_validation(self):
        from scripts.home_copy_validate import calibrate, training_labels

        selected = training_labels("blue")
        rows = {l: (np.ones((20, 8)), np.zeros((20, 4)), np.full(20, 0.4)) for l in selected}
        cfg = calibrate(rows, selected)
        rows["5"] = (np.ones((20, 8)), np.ones((20, 4)), np.full(20, -3))
        self.assertEqual(cfg, calibrate(rows, selected))
        self.assertAlmostEqual(cfg["jaw_zero_deg"], 0.4)

    def test_same_pilot_material(self):
        ordinary = HomeCopy([])
        pilot = HomeCopy([], pilot=CONFIG)
        np.testing.assert_array_equal(ordinary.render(), pilot.render())

    def test_registration(self):
        eye = phone_pose()
        self.assertAlmostEqual(eye[2, 3], 600, delta=8)
        xyz = np.column_stack((CONFIG["marks_xy_mm"], np.zeros(5)))
        rays = (xyz - eye[:3, 3]) @ eye[:3, :3]
        uv = rays @ np.array(CONFIG["phone_K"]).T
        self.assertLess(np.linalg.norm(uv[:, :2] / uv[:, 2:] - CONFIG["marks_uv"], axis=1).max(), 4)

    def test_stack_and_observation(self):
        cwd = Path.cwd()
        sim = HomeCopy(bonus(["red", "blue", "green", "yellow", "blue", "green"]))
        self.assertEqual(Path.cwd(), cwd)
        self.assertEqual(sim.arm.dof, 6)
        sim.step(ticks=sim.hz * 2)
        top = sim.cubes[-1]
        np.testing.assert_allclose(top.pose.p * 1000, [370, 0, 159.5], atol=1)
        visible = sim.render()
        masked = sim.observe()
        self.assertEqual(masked["wrist"].shape, (480, 640, 3))
        self.assertEqual(visible.shape, (720, 1280, 3))
        self.assertGreater(visible[355, 730].max(), 50)
        self.assertEqual(masked["phone"][355, 730].max(), 0)
        self.assertGreater(masked["phone"][350, 550].max(), 0)
        self.assertAlmostEqual(masked["t"], 2)
        # With support removed laterally, a cube must fall rather than float.
        body = top.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        body.set_linear_velocity([0, 0.6, 0])
        sim.step(ticks=sim.hz)
        self.assertLess(top.pose.p[2], 0.03)

    def test_command_delay_and_units(self):
        sim = HomeCopy([], visuals=False)
        q = sim.state.copy()
        q[0] += 10
        with self.assertRaises(ValueError):
            sim.step([np.nan] * 6)
        sim.step(q, ticks=6)
        self.assertGreater(abs(sim.state[0] - q[0]), 9)
        sim.step(ticks=sim.hz)
        self.assertAlmostEqual(sim.state[0], q[0], delta=0.25)
        self.assertAlmostEqual(sim.state[-1], q[-1], delta=0.4)

    @unittest.skipUnless(
        any((ROOT / path).is_dir() for path in ("dataset/home-pilot", "runs/home-pilot")),
        "pilot recordings required",
    )
    def test_miss_and_retry(self):
        from scripts.home_copy_replay import replay

        miss = replay("3a")
        retry = replay("3b")
        self.assertGreater(miss["target_error_mm"], 45)
        self.assertGreater(retry["peak_lift_mm"], 65)
        self.assertLess(retry["target_error_mm"], 20)
