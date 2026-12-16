"""Small regression tests without the TA video archive, GPU, robot or policy."""

import json
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

from so101.actuator.joints import JointDrive
from so101.actuator.ta import demo_degrees, jaw_range
from so101.config import compose_run
from so101.data.supervision import wrist_chain, wrist_pose
from so101.simulator.wrist import near_focus


class CalibratedSimulation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.setup = compose_run("sort_env", ["setup=ta"]).setup
        cls.arm = cls.setup.arm

    def test_paired_follower_units_and_order(self):
        root = Path(__file__).resolve().parents[1]
        directory = (
            root
            / "guidance/track1_details/track1_reference_scripts/calibration/robot_joints"
        )
        raw = np.array(
            [[100, -100, 25, 40, -23, 14, 100, -100, 25, 40, -23, 22]], float
        )
        result = demo_degrees(raw, self.arm)
        for side, offset in (("left", 0), ("right", 6)):
            data = json.loads(
                (directory / f"eai-robot-bi-follower_{side}.json").read_text()
            )
            spans = [
                data[k]["range_max"] - data[k]["range_min"]
                for k in [*self.arm.joints, "gripper"]
            ]
            self.assertEqual(list(self.arm.ta[side].span_ticks), spans)
            expected = raw[0, offset : offset + 6].copy()
            expected[:5] *= np.array(spans[:5]) * 360 / (4095 * 200)
            np.testing.assert_allclose(result[0, offset : offset + 6], expected)
            np.testing.assert_allclose(
                demo_degrees(raw[0, offset : offset + 6], self.arm, side=side), expected
            )
        self.assertEqual(raw[0, 0], 100)
        self.assertNotEqual(result[0, 0], result[0, 6])
        for bad in ([0] * 5, [0] * 7, [np.nan] * 6):
            with self.assertRaises(ValueError):
                demo_degrees(bad, self.arm)

    def test_profiles_and_reset_units(self):
        for task in ("lift", "lift_hold", "stack", "sort"):
            legacy = compose_run(task + "_env").setup.arm
            self.assertNotIn("ta", legacy)
            self.assertEqual(legacy.gripper_drive.damping, 0.08)
            self.assertEqual(
                jaw_range(legacy, "right", -1.0, 1.0), (-1.0, 1.0, (0.0, 100.0))
            )
            with self.assertRaises(ValueError):
                demo_degrees([0] * 6, legacy)
            arm = compose_run(task + "_env", ["setup=ta"]).setup.arm
            self.assertEqual(arm.gripper_drive.damping, 0.42)
            for side in ("left", "right"):
                raw = [*legacy[side + "_home_deg"], legacy[side + "_open_pct"]]
                expected = demo_degrees(raw, arm, side=side)
                np.testing.assert_allclose(
                    [*arm[side + "_home_deg"], arm[side + "_open_pct"]],
                    expected,
                    atol=0.00001,
                )

    def test_drives_stop_at_urdf_limits_and_report_percentage(self):
        robot = Mock()
        joints = []
        for name in [*self.arm.joints, self.arm.gripper_joint]:
            joint = Mock()
            joint.name = name
            joint.get_limits.return_value = np.deg2rad(
                [[-10, 100] if name == "gripper" else [-95, 95]]
            )
            joints.append(joint)
        robot.get_active_joints.return_value = joints
        for side in ("left", "right"):
            drive = JointDrive(robot, self.arm, side=side)
            self.assertAlmostEqual(
                drive.limits[5, 0], self.arm.ta[side].lower_pct, places=4
            )
            for pct, expected in [(0, -10), (31, None), (100, 100)]:
                applied = drive.apply([1, 2, 3, 4, 5, pct])
                robot.qpos = np.array(
                    [j.set_drive_target.call_args.args[0] for j in joints]
                )
                if expected is not None:
                    self.assertAlmostEqual(
                        np.rad2deg(robot.qpos[-1]), expected, places=4
                    )
                else:
                    self.assertEqual(applied[-1], 31)
                np.testing.assert_allclose(drive.read(), applied, atol=1e-5)

    def test_distinct_wrist_origins_and_aim(self):
        left, right = [wrist_chain(self.arm, side=s) for s in ("left", "right")]
        for chain in (left, right):
            p, r, _ = chain[-1]
            np.testing.assert_allclose(p, [0, 0.0383, -0.068], atol=1e-6)
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-8)
            self.assertAlmostEqual(np.linalg.det(r), 1.0)
        self.assertFalse(np.allclose(left[-1][1], right[-1][1]))
        layout = self.setup.layout
        p, _ = wrist_pose(layout, left, np.zeros(6), side="left")
        q, _ = wrist_pose(layout, right, np.zeros(6))
        np.testing.assert_allclose(p - q, [0, 0.362, 0], atol=1e-6)

    def test_near_defocus_preserves_distant_detail(self):
        im = np.zeros((80, 120, 3), np.uint8)
        im[:, 60:] = 255
        depth = np.full((80, 120), 0.2)
        np.testing.assert_array_equal(near_focus(im, depth, 3), im)
        depth[:20] = 0.05
        result = near_focus(im, depth, 3)
        self.assertGreater(result[0, 59, 0], 0)
        np.testing.assert_array_equal(result[-1], im[-1])
