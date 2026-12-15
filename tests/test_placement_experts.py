import unittest
from unittest.mock import patch

import numpy as np
import sapien

from scripts.check_expert_restarts import overlap, run
from scripts.check_expert_robustness import rollout as noisy_rollout
from scripts.evaluate_placement_experts import rollout
from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.expert.placement import SortExpert, StackExpert
from so101.simulator.sort_env import SortEnv
from so101.simulator.stack_env import StackEnv
from so101.trainer.fast_env import TrainingSort


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.limits = JointTargets(**compose_run("training").targets)

    def scene(self, env):
        env.capture_images = False
        self.addCleanup(env.close)
        return env

    def test_stack_expert_leaves_stable_off_center_placement_alone(self):
        env = self.scene(StackEnv())
        teacher = StackExpert()
        # The first three regressions now finish without needing the same retries.
        for seed, offset in [
            (880025, 10300000),
            (892032, 13200000),
            (1990028, 7350000),
        ]:
            original = rollout(env, teacher, seed, 1.0, offset, self.limits)
            self.assertEqual(original["reason"], "success", original)
        result = rollout(env, teacher, 2100005, 1.5, 13000000, self.limits)
        self.assertEqual(result["reason"], "success", result)
        self.assertTrue(
            result["released"] and result["supported"] and result["grasped_red"]
        )
        # This noisy placement used to trigger a second pickup and release.
        self.assertGreater(result["offset_mm"], 5)
        self.assertEqual(result["stable_ticks"], 120)
        self.assertEqual(
            [phase for _, phase in result["phases"]["right"]].count("release"), 1
        )
        first_try = rollout(env, teacher, 6, 1.0, 7350000, self.limits)
        self.assertTrue(first_try["clean_success"], first_try)
        nominal = rollout(env, teacher, 3, 0.0, 7350000, self.limits)
        self.assertTrue(nominal["clean_success"], nominal)
        self.assertEqual(nominal["applied_rmse_deg"], 0.0)

    def test_stack_releases_a_supported_cube_and_retries_a_real_fall(self):
        env = self.scene(StackEnv())
        env.physics_only = True
        obs, _ = env.reset(seed=37)
        previous = obs["state"]["right_arm"]
        red, green = env.cubes["red"], env.cubes["green"]
        env.had_grasp = True
        # Simulate a late takeover above a stack whose center misses by 12 mm.
        env.steps = 600
        env.physics_ticks = env.steps * env.substeps
        center = green.pose.p + [0.012, 0, 0.030]
        red.body.entity.set_pose(sapien.Pose(center) * red.shape.local_pose.inv())
        info = env.step(previous)[-1]
        self.assertTrue(info["red_supported_by_green"])
        self.assertFalse(info["centered"])
        for binary in (False, True):
            expert = StackExpert(self.limits, binary_gripper=binary)
            # Contact can persist until the first open command. The teacher
            # should release even if the jaws still register a grasp.
            with patch.object(env, "grasp", return_value=([], True)):
                command = expert.act(env, previous)
            self.assertEqual(expert.phases["right"], "release")
            self.assertGreater(command[5], previous[5])
            self.assertFalse(expert.close_intents["right"])
            opened = previous.copy()
            opened[5] = 46
            expert.act(env, opened)
            self.assertIn(expert.phases["right"], ("retreat", "done"))

        # Place red back on the table. The previous support must not latch.
        fallen = green.pose.p + [0.06, 0, 0]
        red.body.entity.set_pose(sapien.Pose(fallen) * red.shape.local_pose.inv())
        info = env.step(previous)[-1]
        self.assertFalse(info["red_supported_by_green"])
        expert.act(env, opened)
        self.assertIn(expert.phases["right"], ("approach", "descend", "close"))

    def test_stack_late_recovery_with_restarts(self):
        env = self.scene(StackEnv())
        env.physics_only = True
        row = noisy_rollout(
            env, 3610072, 0, 3.0, self.limits, binary_gripper=True, verify=True
        )
        self.assertEqual(row["reason"], "success", row)
        self.assertGreater(row["steps"], 390)
        self.assertLessEqual(row["steps"], 1350)
        phases = [phase for _, phase in row["phases"]["right"]]
        self.assertIn("close", phases[phases.index("release") + 1 :])
        self.assertGreaterEqual(phases.count("release"), 2)

    @staticmethod
    def place_in_zone(env, role, offset=0.0):
        cube = env.cubes[role]
        xy = np.mean(env.zones[env.destinations[role]], axis=0)
        center = np.r_[xy + [offset, 0], 0.015]
        cube.body.entity.set_pose(sapien.Pose(center) * cube.shape.local_pose.inv())

    def test_sort_counts_simultaneous_placements_without_carry_history(self):
        for env_type in (SortEnv, TrainingSort):
            with self.subTest(scorer=env_type.__name__):
                env = self.scene(env_type())
                env.physics_only = True
                observation, _ = env.reset(seed=37)
                hold = np.concatenate(list(observation["state"].values()))
                for role in env.roles:
                    self.place_in_zone(env, role)
                for _ in range(14):
                    env.step(hold)
                self.assertGreater(env.stable_ticks, 0)
                self.assertFalse(env.done)

                # The center is still in the correct zone, but a face crosses
                # the boundary. The two stretches of dwell must not add up.
                self.place_in_zone(env, "green", offset=0.075)
                env.step(hold)
                self.assertFalse(env.measure()[0]["objects"]["green"]["inside"])
                self.assertEqual(env.stable_ticks, 0)
                self.place_in_zone(env, "green")
                for _ in range(14):
                    env.step(hold)
                    self.assertFalse(env.done)
                _, reward, terminated, truncated, info = env.step(hold)
                self.assertTrue(terminated)
                self.assertFalse(truncated)
                self.assertEqual(reward, 1.0)
                self.assertEqual(info["reason"], "success")
                self.assertEqual(info["stable_ticks"], 120)
                self.assertFalse(info["both_carried"])
                self.assertTrue(all(obj["placed"] for obj in info["objects"].values()))

    def test_sort_expert_continues_after_uncredited_first_placement(self):
        env = self.scene(SortEnv())
        env.physics_only = True
        for binary in (False, True):
            with self.subTest(binary=binary):
                observation, _ = env.reset(seed=37)
                previous = np.concatenate(list(observation["state"].values()))
                self.place_in_zone(env, "red", offset=0.05)
                for _ in range(10):
                    env.step(previous)
                expert = SortExpert(self.limits, binary_gripper=binary)
                for _ in range(300):
                    action = expert.act(env, previous)
                    if env.steps == 10:
                        self.assertEqual(expert.phases["right"], "done")
                        self.assertNotEqual(expert.phases["left"], "park")
                    info = env.step(action)[-1]
                    previous = np.asarray(info["applied_action"], np.float32)
                    if env.done:
                        break
                self.assertEqual(info["reason"], "success", info)
                self.assertEqual(info["carried"], {"left": ["green"], "right": []})

    def test_sort_expert_waits_for_physical_placement(self):
        env = self.scene(SortEnv())
        env.physics_only = True
        observation, _ = env.reset(seed=37)
        hold = np.concatenate(list(observation["state"].values()))
        for _ in range(10):
            env.step(hold)
        self.place_in_zone(env, "green")
        red = env.cubes["red"]
        xy = np.mean(env.zones[env.destinations["red"]], axis=0)
        # Red is inside in XY but is still falling towards the table.
        center = np.r_[xy + [0.05, 0], 0.055]
        red.body.entity.set_pose(sapien.Pose(center) * red.shape.local_pose.inv())
        info = env.step(hold)[-1]
        self.assertTrue(info["objects"]["red"]["inside"])
        self.assertFalse(info["objects"]["red"]["supported"])
        self.assertEqual(info["stable_ticks"], 0)
        expert = SortExpert(self.limits, binary_gripper=True)
        expert.act(env, hold)
        self.assertEqual(expert.phases["right"], "retreat")
        for _ in range(10):
            env.step(hold)
        expert.act(env, hold)
        self.assertEqual(expert.phases["right"], "done")
        self.assertGreater(env.stable_ticks, 0)
        self.assertFalse(env.done)

    def test_sort_noise_is_external_on_both_arms_including_dwell(self):
        env = self.scene(SortEnv())
        teacher = SortExpert()
        seed, offset = 37, 7350000
        noise = np.random.default_rng(seed + offset).standard_normal(
            (env.config.max_steps, 2, 5)
        )
        act, step = teacher.act, env.step
        executed, expected = [], []

        def propose(scene, previous):
            self.assertEqual(len(expected), len(executed))
            if executed:
                np.testing.assert_array_equal(previous, executed[-1])
            nominal = act(scene, previous)
            self.assertEqual(nominal.shape, (12,))
            noisy = nominal.copy().reshape(2, 6)
            noisy[:, :5] += noise[scene.steps]
            command = np.concatenate(
                [
                    self.limits.demonstration(a, b)
                    for a, b in zip(noisy, previous.reshape(2, 6), strict=True)
                ]
            )
            np.testing.assert_array_equal(command[5::6], nominal[5::6])
            expected.append(command)
            return nominal

        def execute(action):
            self.assertEqual(len(expected), len(executed) + 1)
            np.testing.assert_array_equal(action, expected[-1])
            executed.append(action.copy())
            return step(action)

        with patch.object(teacher, "act", propose), patch.object(env, "step", execute):
            result = rollout(env, teacher, seed, 1.0, offset, self.limits)
        self.assertEqual(len(executed), result["steps"])
        self.assertEqual(result["reason"], "success", result)
        self.assertEqual(result["carried"], {"left": ["green"], "right": ["red"]})
        self.assertTrue(all(result["placed"].values()))
        self.assertEqual(result["stable_ticks"], 120)
        self.assertGreater(result["applied_rmse_deg"], 0.8)

    def test_fresh_every_five_matches_full_noisy_episode_and_label_overlap(self):
        # A fresh simulator replays the prefix without calling the teacher.
        # Include a mid-carry branch where the original timer-based expert
        # used to return both arms to park.
        for env_type in (StackEnv, SortEnv):
            with self.subTest(task=env_type.task):
                env = self.scene(env_type())
                seed = 892000
                full, reason = run(env, seed, 1.0, 13200000, 0, self.limits)
                fresh, outcome = run(env, seed, 1.0, 13200000, 5, self.limits)
                self.assertEqual(reason, "success")
                self.assertEqual(outcome, reason)
                self.assertEqual(len(full), len(fresh))
                for (a, b, c), (x, y, z) in zip(full, fresh, strict=True):
                    np.testing.assert_array_equal(a, x)
                    np.testing.assert_array_equal(b, y)
                    self.assertEqual(c, z)
                for index, side in enumerate(env.arms):
                    # Feedback must adjust the grasp on each arm without
                    # crossing into the release range at a restart boundary.
                    grip = [float(row[0][6 * index + 5]) for row in full]
                    transport = [
                        i
                        for i, row in enumerate(full)
                        if row[2][side] in ("raise", "carry", "lower")
                    ]
                    self.assertTrue(all(16.99 <= grip[i] <= 24.01 for i in transport))
                    eased = [i for i in transport if grip[i] > grip[i - 1] + 0.01]
                    self.assertTrue(eased)
                    for i in eased:
                        self.assertEqual(i % 3, 0)
                        self.assertLessEqual(grip[i] - grip[i - 1], 1.50001)
                    release = next(
                        i for i, row in enumerate(full) if row[2][side] == "release"
                    )
                    self.assertGreater(grip[release], 25.0)
                commands = [row[1] for row in full]
                start = next(
                    i for i, row in enumerate(full) if row[2]["right"] == "carry"
                )
                self.assertEqual(overlap(env, seed, commands, start, self.limits), 25)
                env.close()

    def test_stack_requires_continuous_support_without_offset_limit(self):
        env = self.scene(StackEnv())
        env.physics_only = True
        for offset, stays_on_top in ((0.012, True), (0.026, False)):
            with self.subTest(offset=offset):
                observation, _ = env.reset(seed=37)
                hold = observation["state"]["right_arm"]
                red, green = env.cubes["red"], env.cubes["green"]
                # Start immediately after release and let physics settle or tip the cube.
                env.had_grasp = True
                center = green.pose.p + [offset, 0, 0.030]
                red.body.entity.set_pose(
                    sapien.Pose(center) * red.shape.local_pose.inv()
                )
                for _ in range(14):
                    env.step(hold)
                    self.assertFalse(env.done)
                _, reward, terminated, truncated, info = env.step(hold)
                self.assertFalse(truncated)
                self.assertFalse(info["centered"])
                self.assertGreater(info["center_offset_m"], 0.010)
                self.assertEqual(info["red_supported_by_green"], stays_on_top)
                self.assertEqual(terminated, stays_on_top)
                self.assertEqual(reward, float(stays_on_top))
                self.assertEqual(info["stable_ticks"], 120 if stays_on_top else 0)

    def test_placement_deadlines_are_45_seconds(self):
        for env_type in (StackEnv, SortEnv):
            with self.subTest(task=env_type.task):
                self.check_deadline(self.scene(env_type()))

    def check_deadline(self, env):
        self.assertEqual(env.config.max_steps, 45 * env.config.control_hz)
        observation, _ = env.reset(seed=37)
        hold = np.concatenate(
            [observation["state"][side + "_arm"] for side in env.arms]
        )
        env.steps = env.config.max_steps - 2
        self.assertFalse(env.step(hold)[3])
        _, _, terminated, truncated, info = env.step(hold)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["reason"], "timeout")
        self.assertEqual(info["step"], 1350)

    def test_sort_unperturbed_and_reset(self):
        env = self.scene(SortEnv())
        expert = SortExpert()
        result = rollout(env, expert, 37, 0.0, 7350000, self.limits)
        self.assertTrue(result["clean_success"], result)
        self.assertEqual(result["applied_rmse_deg"], 0.0)
        expert.reset()
        self.assertFalse(expert.phases)
