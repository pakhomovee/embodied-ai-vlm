from itertools import chain, repeat
from types import SimpleNamespace
import unittest

import numpy as np
import sapien

from so101.config import compose_run
from so101.simulator.lift_env import LiftEnv


def reference_actions(env, config):
    hold_grip_stages = config.get("hold_grip_stages", [len(config.targets) - 1])
    for index, target in enumerate(config.targets):
        start = env.drives["right"].read()
        if index in hold_grip_stages:
            # Maintain the loaded grip during transport.
            start[-1] = target[-1]
        for tick in range(config.ramp_steps + config.hold_steps):
            yield start + (np.array(target) - start) * min(1, (tick + 1) / config.ramp_steps)


class LiftHoldTest(unittest.TestCase):
    def test_lift_deadline_is_45_seconds_with_or_without_hold(self):
        for config in ("lift_env", "lift_hold_env"):
            with self.subTest(config=config):
                env = LiftEnv(compose_run(config))
                self.addCleanup(env.close)
                env.capture_images = False
                env.physics_only = True
                self.assertEqual(env.config.max_steps, 45 * env.config.control_hz)
                action = env.reset(seed=37)[0]["state"]["right_arm"]
                env.steps = 1348
                env.physics_ticks = env.steps * env.substeps
                self.assertFalse(env.step(action)[3])
                _, _, terminated, truncated, info = env.step(action)
                self.assertFalse(terminated)
                self.assertTrue(truncated)
                self.assertEqual((info["step"], info["reason"]), (1350, "timeout"))
                self.assertEqual(info["physics_ticks"], 45 * env.station.scene.physics_hz)
                env.close()

    def test_timer_counts_elapsed_ticks_and_restarts_after_a_slip(self):
        env = LiftEnv(compose_run("lift_hold_env"))
        self.addCleanup(env.close)
        cube_pose = sapien.Pose([0.25, 0.1, 0.075])
        body = SimpleNamespace(entity=SimpleNamespace(pose=cube_pose), linear_velocity=np.zeros(3),
                               angular_velocity=np.zeros(3))
        cube = SimpleNamespace(body=body, pose=cube_pose,
                               bounds=lambda: (cube.pose.p - .015, cube.pose.p + .015))
        env.cubes = {"red": cube}
        env.contacts = lambda: ()
        grasped = True
        env.grasp = lambda _: (["fixed", "moving"] if grasped else [], grasped)
        env.physics_ticks = 0

        def tick():
            env.physics_ticks += 1
            return env.measure_tick()

        self.assertEqual(tick()[0]["hold_ticks"], 0)
        for _ in range(40):
            tick()
        self.assertEqual(env.measure()[0]["hold_ticks"], 40)
        grasped = False
        info, reason = tick()
        self.assertIsNone(reason)
        self.assertEqual(info["hold_interruptions"], ["grasp"])
        self.assertEqual(info["longest_hold_ticks"], 40)
        self.assertIsNone(info["hold_anchor_m"])

        grasped = True
        tick()
        cube.pose = sapien.Pose([0.27, 0.1, 0.075])
        info, reason = tick()
        self.assertIn("drift", info["hold_interruptions"])
        self.assertIsNone(reason)
        cube.pose = sapien.Pose([0.27, 0.1, 0.06])
        self.assertIsNone(tick()[0]["hold_anchor_m"])
        cube.pose = cube_pose
        tick()
        for _ in range(719):
            info, reason = tick()
        self.assertIsNone(reason)
        self.assertEqual(info["hold_ticks"], 719)
        self.assertEqual(env.measure()[0]["hold_ticks"], 719)
        info, reason = tick()
        self.assertEqual((info["hold_ticks"], reason), (720, "success"))

    def test_physical_reference_holds_the_loaded_cube(self):
        env = LiftEnv(compose_run("lift_hold_env"))
        self.addCleanup(env.close)
        reference = compose_run("lift_reference")
        env.reset(seed=reference.seed)
        cross = None
        for action in chain(reference_actions(env, reference), repeat(reference.targets[-1])):
            _, reward, terminated, truncated, info = env.step(action)
            if cross is None and info["first_crossing_tick"] is not None:
                cross = info["first_crossing_tick"]
                self.assertEqual(reward, 0)
            if terminated or truncated:
                break
        self.assertEqual((reward, terminated, truncated, info["reason"]), (1, True, False, "success"))
        self.assertEqual(info["hold_ticks"], 720)
        self.assertGreaterEqual(info["physics_ticks"] - cross, 720)
        self.assertTrue(info["grasped"])
        self.assertGreaterEqual(info["bottom_height_m"], .05)

    def test_fast_motion_inside_pose_limits_qualifies(self):
        env = LiftEnv(compose_run("lift_hold_env"))
        self.addCleanup(env.close)
        body = SimpleNamespace(entity=SimpleNamespace(pose=sapien.Pose()))
        cube = SimpleNamespace(body=body, bounds=lambda: (cube.pose.p - .015, cube.pose.p + .015))
        env.cubes = {"red": cube}
        env.contacts = lambda: ()
        env.grasp = lambda _: (["fixed", "moving"], True)
        for tick in range(1, 722):
            env.physics_ticks = tick
            x = .0015 * np.sin(2 * np.pi * 10 * (tick - 1) / 240)
            half = np.deg2rad(1.4 * np.sin(2 * np.pi * 10 * (tick - 1) / 240))
            cube.pose = sapien.Pose([.25 + x, .1, .075], [np.cos(half), 0, 0, np.sin(half)])
            info, reason = env.measure_tick()
            if tick < 721:
                self.assertIsNone(reason)
        self.assertGreater(info["linear_m_s"], .02)
        self.assertGreater(info["angular_rad_s"], .25)
        self.assertEqual((reason, info["hold_ticks"]), ("success", 720))

    def test_overlapping_starts_and_rotation_about_any_axis(self):
        env = LiftEnv(compose_run("lift_hold_env"))
        self.addCleanup(env.close)
        self.assertEqual((env.max_drift, env.config.hold_rotation_deg), (.003, 3.))

        def tick(t, mm, angle, sign=1):
            env.physics_ticks = t
            half = np.deg2rad(angle / 2)
            quat = sign * np.array([np.cos(half), np.sin(half), 0, 0])
            return env._advance_hold(np.array([mm / 1000, 0., .08]), quat, True, .05)

        tick(1, 0, 0)
        tick(2, 2, 2)
        self.assertEqual(tick(3, 3, 3, -1), [])
        self.assertEqual(env.hold_ticks, 2)
        self.assertEqual(tick(4, 3.1, 3), ["drift"])
        self.assertEqual(env.hold_ticks, 2)  # Start at tick 2 remains valid.
        self.assertEqual(tick(5, 3.1, 5.1), ["rotation"])
        self.assertEqual(env.hold_ticks, 2)
        self.assertEqual(tick(6, 3.1, 9), ["rotation"])
        self.assertEqual(env.hold_ticks, 0)

    def test_slow_rotation_beyond_three_degrees_prevents_success(self):
        env = LiftEnv(compose_run("lift_hold_env"))
        self.addCleanup(env.close)
        center = np.array([.25, .1, .075])
        for t in range(721):
            env.physics_ticks = t
            half = np.deg2rad(t * 4 / 720 / 2)
            env._advance_hold(center, np.array([np.cos(half), 0, np.sin(half), 0]), True, .06)
        self.assertEqual(env.longest_hold_ticks, 540)
        self.assertLess(env.hold_ticks, env.required_ticks)
