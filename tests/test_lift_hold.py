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
        env.hold_anchor = env.first_crossing_tick = None
        env.hold_ticks = env.longest_hold_ticks = env.physics_ticks = 0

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
        # Isolate the exact dwell boundary from the motion filter settling time.
        env._reset_hold()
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

    def test_oscillation_cannot_cancel_out_in_hold_filter(self):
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
            cube.pose = sapien.Pose([.25 + x, .1, .075])
            info, reason = env.measure_tick()
            self.assertIsNone(reason)
        self.assertGreater(info["linear_m_s"], env.config.hold_linear_m_s)
        self.assertEqual(info["hold_ticks"], 0)
