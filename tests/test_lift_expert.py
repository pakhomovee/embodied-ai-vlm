import unittest

import numpy as np

from scripts.evaluate_lift_expert import rollout
from so101.config import compose_run
from so101.evaluation.rollouts import make_env
from so101.expert.lift import LiftExpert, grasp_yaw, vertical_ik


class LiftExpertTest(unittest.TestCase):
    def setUp(self):
        self.env = make_env("lift")
        self.addCleanup(self.env.close)
        self.env.capture_images = False
        self.expert = LiftExpert()

    def test_gripper_ramp_and_measured_feedback(self):
        grip = self.expert.gripper
        self.assertEqual(self.expert.version, 6)
        self.assertEqual(grip.target(24., 27., close=False, carrying=False, step=0), 34.)
        self.assertEqual(grip.target(44., 45., close=False, carrying=False, step=1), 46.)
        previous = 46.
        for step, expected in enumerate([42., 38., 34., 30., 26., 22., 18., 17.]):
            previous = grip.target(previous, 30., close=True, carrying=False, step=step)
            self.assertEqual(previous, expected)
        self.assertEqual(grip.target(17., 30., close=True, carrying=True, step=8), 17.)
        self.assertEqual(grip.target(17., 30., close=True, carrying=True, step=9), 18.5)
        self.assertEqual(grip.target(21., 23., close=True, carrying=True, step=12), 19.)
        self.assertEqual(grip.target(17., 15., close=True, carrying=True, step=15), 12.)

    def test_first_centimeter_of_lift_cannot_retrigger_close(self):
        # An earlier feedback prototype stalled at this seed on its first lift command.
        env, expert = self.env, self.expert
        previous = env.reset(seed=1950000)[0]["state"]["right_arm"]
        lifting = adjusted = False
        while not env.done:
            height = env.bounds()[0][2]
            command = expert.act(env, previous)
            if expert.phase == "lift":
                lifting = True
                if height < .01:
                    self.assertAlmostEqual(command[5], 17., places=4)
                elif command[5] > previous[5] + .01:
                    self.assertEqual(env.steps % 3, 0)
                    self.assertLessEqual(command[5] - previous[5], 1.50001)
                    adjusted = True
            if lifting:
                self.assertIn(expert.phase, ("lift", "hold"))
            info = env.step(command)[-1]
            previous = command
        self.assertTrue(lifting and adjusted)
        self.assertEqual(info["reason"], "success")
        self.assertLessEqual(info["hold_drift_m"], .003)
        self.assertLessEqual(info["hold_rotation_deg"], 3.)

    def test_vertical_ik_matches_reference(self):
        reference = compose_run("lift_reference")
        self.env.reset(seed=reference.seed)
        shoulder = self.env.world.right.links[1].entity_pose.p.astype(float)
        pose = self.env.cubes["red"].pose
        yaw = grasp_yaw(pose, shoulder)
        goal = vertical_ik(shoulder, pose.p[:2], yaw, .109)
        np.testing.assert_allclose(goal, reference.targets[1][:5], atol=.005)

    def test_commands_and_takeover_during_grasp(self):
        env, expert = self.env, self.expert
        observation, _ = env.reset(seed=4)
        previous = observation["state"]["right_arm"]
        took_over = False
        while not env.done:
            action = expert.act(env, previous)
            adapter = expert.targets
            np.testing.assert_array_equal(adapter.command(adapter.label(action), previous), action)
            self.assertTrue(np.all(abs(action - previous) <= adapter.slew + 1e-5))
            _, _, _, _, info = env.step(action)
            np.testing.assert_array_equal(info["applied_action"], action)
            previous = action
            if not took_over and info["grasped"] and info["bottom_height_m"] > .06:
                expert.reset()
                took_over = True
        self.assertTrue(took_over)
        self.assertEqual(info["reason"], "success")
        self.assertEqual(info["hold_ticks"], 720)

    def test_fresh_expert_every_five_steps_matches_all_issued_commands(self):
        # An independently labeled query has no access to the controller that
        # produced the prefix. Check both the target and the phase on every tick.
        env = self.env
        obs, _ = env.reset(seed=4)
        previous = obs["state"]["right_arm"]
        phases = set()
        saw_servo_error = False
        while not env.done:
            if env.steps % 5 == 0:
                fresh = LiftExpert(self.expert.targets)
                fresh.reset(resume_motion=True)
            expected = self.expert.act(env, previous)
            actual = fresh.act(env, previous)
            np.testing.assert_array_equal(actual, expected)
            self.assertEqual(fresh.phase, self.expert.phase)
            phases.add(fresh.phase)
            if fresh.phase == "hold":
                # Unlike v2, the arm returns to an absolute reference. The
                # elbow can give slightly under load while the other axes settle.
                np.testing.assert_allclose(actual[[0, 1, 3, 4]], [0, -100, 94.99, 0], atol=2.)
                self.assertLess(abs(actual[2] + 12), 2.)
                measured = env.drives["right"].read()[:5]
                saw_servo_error |= np.max(abs(measured - previous[:5])) > .1
            info = env.step(actual)[-1]
            previous = actual
        self.assertEqual(phases, {"clear", "approach", "descend", "close", "lift", "hold"})
        self.assertTrue(saw_servo_error)
        self.assertEqual(info["reason"], "success")

    def test_teacher_chunk_overlap_from_independent_prefix_replay(self):
        from so101.expert.branches import teacher_chunk

        env, expert = self.env, self.expert
        obs, _ = env.reset(seed=991003)
        previous = obs["state"]["right_arm"]
        first, valid = teacher_chunk(env, expert, previous, 30)
        self.assertTrue(valid.all())
        obs, _ = env.reset(seed=991003)
        previous = obs["state"]["right_arm"]
        for target in first[:5]:
            previous = expert.targets.command(target, previous)
            env.step(previous)
        second, valid = teacher_chunk(env, LiftExpert(expert.targets), previous, 30)
        self.assertTrue(valid.all())
        np.testing.assert_array_equal(first[5:], second[:25])

    def test_descent_continues_across_alignment_boundary(self):
        from scripts.check_lift_noise import rollout as noise_rollout

        # This approach briefly returned to hover with a discontinuous gate.
        row = noise_rollout(self.env, 846020, 0.)
        self.assertTrue(row["clean_success"], row)

    def test_execution_noise_is_applied_after_the_only_expert_call(self):
        from unittest.mock import patch
        from scripts.check_lift_noise import rollout as noise_rollout
        from so101.actuator.targets import JointTargets

        env = self.env
        limits = JointTargets(**compose_run("training").targets)
        shocks = np.random.default_rng(1810000).standard_normal((env.config.max_steps, 5))
        original_act, original_step = LiftExpert.act, env.step
        applied = []
        requested = []

        def act(expert, scene, prev):
            self.assertIs(type(expert.targets), JointTargets)
            self.assertEqual(len(requested), len(applied))
            if applied:
                np.testing.assert_array_equal(prev, applied[-1])
            target = original_act(expert, scene, prev)
            noisy = target.copy()
            noisy[:5] += .35 * shocks[len(requested)]
            requested.append(limits.demonstration(noisy, prev))
            return target

        def step(command):
            self.assertEqual(len(requested), len(applied) + 1)
            np.testing.assert_array_equal(command, requested[-1])
            applied.append(command.copy())
            return original_step(command)

        with patch.object(LiftExpert, "act", act), patch.object(env, "step", step):
            row = noise_rollout(env, 810000, .35)
        self.assertTrue(row["clean_success"], row)
        self.assertEqual(len(applied), row["steps"])
        self.assertEqual(row["hold_ticks"], 720)
        self.assertGreater(row["commanded_rmse_deg"], .3)

    def test_noise_stops_on_first_hold_command_even_after_a_retry(self):
        from scripts.check_lift_noise import rollout as noise_rollout

        legacy = noise_rollout(self.env, 865004, 1., 7350000, version=5, stop_at_hold=True)
        self.assertTrue(legacy["rollbacks"])
        self.assertEqual(legacy["reason"], "success")
        revised = noise_rollout(self.env, 865004, 1., 7350000, stop_at_hold=True)
        self.assertEqual(revised["reason"], "success")
        self.assertFalse(revised["rollbacks"])

        def run(stop):
            actions = []

            def record(env, phase, injecting, info, nominal, applied):
                actions.append(applied.copy())
                if not injecting:
                    np.testing.assert_array_equal(applied, nominal)

            result = noise_rollout(self.env, 2100016, 1.5, 13000000, stop_at_hold=stop, observe=record)
            return result, np.array(actions)

        quiet, stopped = run(True)
        continuous, always = run(False)
        split = quiet["first_hold_step"] - 1
        self.assertEqual(quiet["noisy_steps"], split)
        self.assertEqual(quiet["first_hold_step"], continuous["first_hold_step"])
        np.testing.assert_array_equal(stopped[:split], always[:split])
        self.assertFalse(np.array_equal(stopped[split], always[split]))
        self.assertTrue(quiet["rollbacks"])
        self.assertFalse(quiet["clean_success"])
        self.assertEqual(quiet["reason"], "success")
        self.assertEqual(continuous["reason"], "timeout")

    def test_hold_corrects_a_displaced_target_on_the_following_tick(self):
        env, expert = self.env, self.expert
        prev = env.reset(seed=4)[0]["state"]["right_arm"]
        while not env.done and env.hold_ticks < 120:
            prev = expert.act(env, prev)
            env.step(prev)
        self.assertFalse(env.done)
        action = expert.act(env, prev)
        action[0] += 1.
        applied = expert.targets.demonstration(action, prev)
        env.step(applied)
        corrected = expert.act(env, applied)
        self.assertEqual(expert.phase, "hold")
        self.assertAlmostEqual(applied[0], 1., places=4)
        self.assertAlmostEqual(corrected[0], 0., places=4)

    def test_recovers_from_forced_release_and_resets(self):
        row = rollout(self.env, self.expert, 801006, force_release=True)
        self.assertTrue(row["lost_after_release"])
        self.assertGreaterEqual(row["retries"], 1)
        self.assertEqual(row["reason"], "success")
        self.expert.reset()
        self.assertEqual(self.expert.phase, "start")
        self.assertEqual(self.expert.retries, 0)


if __name__ == "__main__":
    unittest.main()
