"""TA simulator integration checks. No recordings, devices or policy files."""

import unittest

import numpy as np

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data.supervision import wrist_chain, wrist_pose
from so101.simulator.lift_env import LiftEnv
from so101.simulator.setup import station_from
from so101.simulator.sort_env import SortEnv


class FixedStation(unittest.TestCase):
    def test_front_camera_by_task(self):
        for task, overrides, x in (
            ("lift", [], 0.25356),
            ("lift_hold", [], 0.25356),
            ("stack", [], 0.25356),
            ("sort", [], 0.25793),
            ("sort", ["setup.front_view=sort_A"], 0.26363),
        ):
            cfg = compose_run(task + "_env", ["setup=ta_fixed", *overrides])
            self.assertAlmostEqual(station_from(cfg.setup).cameras.front_from_near_m, x)
        for profile in ("track1", "ta"):
            setup = compose_run("sort_env", ["setup=" + profile]).setup
            self.assertAlmostEqual(station_from(setup).cameras.front_from_near_m, 0.26)

    def test_both_wrist_cameras_match_projected_geometry(self):
        cfg = compose_run("sort_env", ["setup=ta_fixed"])
        env = SortEnv(cfg)
        self.addCleanup(env.close)
        obs, _ = env.reset(seed=17)
        self.assertEqual(set(obs["images"]), {"front", "left_wrist", "right_wrist"})
        for side, camera in (
            ("left", env.world.left_wrist),
            ("right", env.world.wrist),
        ):
            arm = cfg.setup.arm
            q = obs["state"][side + "_arm"]
            chain = wrist_chain(arm, side=side)
            p, r = wrist_pose(cfg.setup.layout, chain, q, side=side)
            actual = camera.global_pose.to_transformation_matrix()
            np.testing.assert_allclose(actual[:3], np.c_[r, p], atol=2e-6)
            np.testing.assert_allclose(chain[-1][0], [0.002, 0.0663, -0.008], atol=1e-6)
            focal = arm.ta[side].wrist_focal_px
            expected = [[focal, 0, 320], [0, focal, 240], [0, 0, 1]]
            np.testing.assert_allclose(
                camera.get_intrinsic_matrix(), expected, atol=0.001
            )
            image = obs["images"][side + "_wrist"]
            self.assertEqual(image.shape, (480, 640, 3))
            self.assertGreater(float(image.std()), 1)

    def test_policy_units_and_model_limits(self):
        cfg = compose_run("lift_env", ["setup=ta_fixed"])
        env = LiftEnv(cfg)
        self.addCleanup(env.close)
        env.capture_images = False
        env.reset(seed=11)
        drive = env.drives["right"]
        adapter = JointTargets(**compose_run("training").targets)
        adapter.validate_drive(drive)
        self.assertAlmostEqual(drive.apply(adapter.lower)[5], 18.39677, places=4)
        adapter.upper[0] = 180.0
        with self.assertRaises(ValueError):
            adapter.validate_drive(drive)
        shifts = np.asarray(cfg.setup.arm.ta.right.joint_delta_deg)
        for vector in ([8, -20, 42, 75, 4, 33], [200] * 6, [-200] * 6):
            applied = drive.apply(vector)
            angles = drive.model_angles(applied)
            np.testing.assert_allclose(
                np.rad2deg(angles[:5]), applied[:5] + shifts, atol=2e-5
            )
            pose = drive.arm.qpos.copy()
            pose[drive.indices] = angles
            drive.arm.set_qpos(pose)
            np.testing.assert_allclose(drive.read(), applied, atol=2e-5)
            for joint, angle in zip(drive.joints, angles, strict=True):
                low, high = joint.get_limits()[0]
                self.assertLessEqual(low - 1e-6, angle)
                self.assertLessEqual(angle, high + 1e-6)

    def test_step_round_trip_and_settled_reset(self):
        cfg = compose_run("lift_env", ["setup=ta_fixed"])
        env = LiftEnv(cfg)
        self.addCleanup(env.close)
        env.capture_images = False
        before, _ = env.reset(seed=7)
        action = before["state"]["right_arm"]
        after, _, _, _, info = env.step(action)
        np.testing.assert_allclose(info["applied_action"], action, atol=0.01)
        np.testing.assert_allclose(after["state"]["right_arm"], action, atol=0.5)
