"""Regression tests on synthetic commands, without the demonstration archive."""

import unittest
from unittest.mock import patch

import numpy as np
import sapien

from scripts import replay_ta_fixed as replay
from scripts.motor_contact_trace import ContactTrace
from scripts.replay_motor_response import start_scene
from so101.simulator import station
from so101.simulator.motor_driver import SimDriver
from so101.simulator.motor_physics import (
    _calibration,
    make_physical_env,
    prepare_station,
)


def physical_env(task, fitted=True):
    env = replay.replay_env(task, None, "station_8490", wrist_fit=fitted)
    env.capture_images = False
    env.config.max_steps = 100
    return env


class ReadOnlyArm:
    """Forbid direct motion or external force commands after reset."""

    def __init__(self, arm):
        object.__setattr__(self, "_arm", arm)

    def __setattr__(self, name, value):
        raise AssertionError(f"Direct write to {name}")

    def __getattr__(self, name):
        if name in {"set_qpos", "set_qvel", "set_qf", "set_pose", "set_root_pose"}:
            raise AssertionError(name)
        return getattr(self._arm, name)


class PhysicalDriveTest(unittest.TestCase):
    def make(self, task="lift", fitted=True):
        env = physical_env(task, fitted)
        self.addCleanup(env.close)
        return env

    def test_prepare_before_reset_and_only_once(self):
        env = self.make("sort")
        left = env.station.arm.ta.left
        original = np.array(left.joint_delta_deg)
        before = sapien.physx.get_scene_config().bounce_threshold
        prepare_station(env)
        prepare_station(env)
        delta = _calibration()["stations"]["sort"]["left"]["correction"]["joint_delta_deg"]
        np.testing.assert_allclose(left.joint_delta_deg, original + delta)
        env.reset(seed=17)
        self.assertEqual(sapien.physx.get_scene_config().bounce_threshold, before)
        with self.assertRaisesRegex(ValueError, "physical"):
            SimDriver(env, profile="tracking")
        SimDriver(env, profile="physical")
        with self.assertRaises(RuntimeError):
            SimDriver(env, profile="physical")
        with self.assertRaises(ValueError):
            prepare_station(self.make("lift", False))

        fresh = self.make("sort")
        np.testing.assert_array_equal(
            fresh.station.arm.ta.left.joint_delta_deg, original
        )
        fresh.reset(seed=17)
        with self.assertRaises(RuntimeError):
            prepare_station(fresh)
        with self.assertRaises(RuntimeError):
            SimDriver(fresh, profile="physical")

    def test_scene_constructor_restores_process_settings_on_failure(self):
        before = sapien.physx.get_scene_config().bounce_threshold
        with (
            patch.object(
                sapien.physx, "PhysxCpuSystem", side_effect=RuntimeError("test")
            ),
            self.assertRaisesRegex(RuntimeError, "test"),
        ):
            station._make_scene({"bounce_threshold_m_s": 0.1})
        self.assertEqual(sapien.physx.get_scene_config().bounce_threshold, before)
        for value in (-1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                station._make_scene({"bounce_threshold_m_s": value})

    def test_clock_feedback_limits_history_and_reset(self):
        for task in ("lift", "stack", "sort"):
            with self.subTest(task=task):
                env = prepare_station(self.make(task))
                env.config.max_steps = 3
                obs, _ = env.reset(seed=40)
                start = np.concatenate(list(obs["state"].values()))
                drive = env.drives["right"]
                initial = drive.arm.qpos.copy()
                driver = SimDriver(env, profile="physical")
                np.testing.assert_array_equal(drive.arm.qpos, initial)
                for joint in drive.joints:
                    self.assertGreater(joint.force_limit, 0.0)
                    self.assertLess(joint.force_limit, 4.0)
                with self.assertRaises(ValueError):
                    driver.step(start[:-1])
                with self.assertRaises(ValueError):
                    driver.step(start * np.nan)
                self.assertEqual(env.physics_ticks, 0)
                command = start + 10000.0
                expected = np.concatenate(
                    [d.command_limits[:, 1] for d in env.drives.values()]
                )
                trace = ContactTrace(env, 3)
                result = []
                for i in range(3):
                    y, _, term, truncated, info = driver.step(
                        command, observe_tick=trace.tick
                    )
                    result.append(np.concatenate(list(y["state"].values())))
                    np.testing.assert_array_equal(
                        result[-1],
                        np.concatenate([d.read() for d in env.drives.values()]),
                    )
                    self.assertEqual(trace.count, (i + 1) * 8)
                    self.assertEqual(info["physics_ticks"], trace.count)
                    self.assertFalse(term)
                    self.assertEqual(truncated, i == 2)
                    for d in env.drives.values():
                        np.testing.assert_array_equal(d.arm.qf, np.zeros_like(d.arm.qf))
                self.assertFalse(np.allclose(result[-1], info["applied_action"]))
                env.reset(seed=40)
                with self.assertRaises(RuntimeError):
                    driver.step(command)
                new = SimDriver(env, profile="physical")
                for row in result:
                    obs = new.step(expected)[0]
                    np.testing.assert_array_equal(
                        row, np.concatenate(list(obs["state"].values()))
                    )

    def test_normal_step_uses_the_calibrated_drive(self):
        with self.assertRaises(ValueError):
            make_physical_env("unknown")
        for name in ("lift", "stack", "sort"):
            with self.subTest(task=name):
                env = make_physical_env(name, capture_images=False)
                self.addCleanup(env.close)
                first, _ = env.reset(seed=74)
                action = np.concatenate(list(first["state"].values())) + 3.0
                obs, _, _, _, info = env.step(action)
                self.assertEqual(env._physical_driver.profile, "physical")
                self.assertEqual(env.physics_ticks, 8)
                original = env._physical_driver
                env.reset(seed=74)
                explicit = SimDriver(env, profile="physical")
                self.assertIsNot(original, explicit)
                other, _, _, _, more = explicit.step(action)
                np.testing.assert_array_equal(
                    info["applied_action"], more["applied_action"]
                )
                for key in obs["state"]:
                    np.testing.assert_array_equal(
                        obs["state"][key], other["state"][key]
                    )
                env.step(action)
                self.assertEqual(env.physics_ticks, 16)

    def test_pickup_release_and_empty_space(self):
        # Two identical command sequences. Moving the block 9 cm sideways
        # before starting should remove the grip and the mechanical jaw stop.
        env = prepare_station(self.make())
        q0 = np.array([30.0, -13.6, 51.5, 64.5, 27.5, 44.0])

        def replay_grip(y):
            start_scene(env, {"red_x_m": 0.19, "red_y_m": y, "red_yaw_rad": 0.0}, q0)
            d = env.drives["right"]
            d.arm = ReadOnlyArm(d.arm)
            trace = ContactTrace(env, 85)
            driver = SimDriver(env, profile="physical")
            height, opening = [], []
            for step in range(85):
                u = np.array(
                    [30.0, -13.5, 48.1, 63.7, 27.7, 21.0 if step < 55 else 48.0]
                )
                u[1] -= 14.0 * np.clip((step - 12.0) / 22.0, 0.0, 1.0)
                obs, _, done, timed_out, _ = driver.step(u, observe_tick=trace.tick)
                self.assertFalse(done or timed_out)
                height.append(env.cubes["red"].pose.p[2] * 1000.0)
                opening.append(np.concatenate(list(obs["state"].values()))[5])
            return np.array(height), np.array(opening), trace

        h, jaw, trace = replay_grip(0.044)
        h0, jaw0, empty = replay_grip(0.134)
        self.assertGreater(min(h[40:54]), 34.0)
        self.assertLess(max(h0), 16.0)
        self.assertGreater(min(jaw[40:54] - jaw0[40:54]), 5.0)
        self.assertAlmostEqual(h[-1], 15.0, delta=0.6)
        self.assertAlmostEqual(jaw[-1], jaw0[-1], delta=0.6)
        for finger in ["right_fixed", "right_moving"]:
            i = list(trace.output["partners"]).index(finger)
            self.assertGreater(trace.impulse[40:54, :, :, i].sum(), 0.01)
            self.assertEqual(empty.impulse[:, :, :, i].sum(), 0.0)
            self.assertEqual(trace.impulse[-10:, :, :, i].sum(), 0.0)
        np.testing.assert_allclose(np.linalg.norm(trace.quat, axis=-1), 1.0, atol=2e-5)
        self.assertGreater(trace.impulse[-10:, :, :, 0].sum(), 0.0)
        with self.assertRaises(RuntimeError):
            trace.tick({}, 1)


if __name__ == "__main__":
    unittest.main()
