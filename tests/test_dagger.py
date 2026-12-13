"""DAgger student history, branch replay, masking and supervised updates."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np
from omegaconf import OmegaConf

from so101.config import compose_run


@unittest.skipUnless(find_spec("torchrl"), "install the training extra")
class DaggerTest(unittest.TestCase):
    def setUp(self):
        import torch
        from so101.policy.actor import ChunkActor, InferencePolicy

        torch.set_num_threads(2)
        torch.manual_seed(11)
        self.targets = OmegaConf.to_container(compose_run("training").targets)
        self.model = dict(width=32, height=32, horizon=6, execute=5, history_stride=5,
                          previous_command=False, hidden=32, heads=4, layers=1, dropout=0.)
        self.actor = ChunkActor(**self.model)
        self.policy = InferencePolicy(self.actor, "lift", self.model, self.targets, "cpu")

    def test_expert_warmup_preserves_student_seeds(self):
        from so101.trainer.dagger import round_schedule

        cfg = compose_run("dagger").dagger
        excluded = {cfg.seed_start}
        original = list(round_schedule(cfg, excluded))
        cfg.initial_expert_episodes = 5
        first, *rest = round_schedule(cfg, excluded)
        self.assertEqual(first[0], "expert")
        self.assertEqual(len(first[1]), 5)
        self.assertEqual((first[2].max_query_step, first[2].queries_per_episode), (0, 1))
        self.assertEqual([r[1] for r in rest], [r[1] for r in original])
        train = {seed for _, seeds, _ in rest for seed in seeds}
        self.assertFalse(set(first[1]) & (train | excluded))
        self.assertFalse(train & excluded)

    def test_queries_from_distinct_execution_boundaries(self):
        from so101.trainer.dagger import query_steps

        cfg = SimpleNamespace(max_query_step=29, queries_per_episode=3)
        rng = np.random.default_rng(42)
        for _ in range(20):
            steps = query_steps(cfg, 5, rng)
            self.assertEqual([s // 10 for s in steps], [0, 1, 2])
            self.assertTrue(all(s % 5 == 0 for s in steps))
        cfg.queries_per_episode = 7
        with self.assertRaises(ValueError):
            query_steps(cfg, 5, rng)

    def test_student_only_then_independent_replays(self):
        from so101.evaluation.rollouts import make_env
        from so101.expert.branches import branch_state, label_episode
        from so101.expert.lift import LiftExpert
        from so101.trainer.dagger import student_prefix

        overrides = ["max_steps=12"]
        env = make_env("lift", overrides)
        self.addCleanup(env.close)
        steps = [0, 5, 10]
        inputs, states, commands = student_prefix(env, self.policy, 7, steps)
        self.assertEqual(len(commands), 10)
        self.assertEqual(set(inputs[1]), {"rgb", "joints"})
        np.testing.assert_array_equal(inputs[1]["rgb"][1], inputs[2]["rgb"][0])
        targets = self.policy.history.targets
        np.testing.assert_array_equal(inputs[1]["joints"][2], targets.norm(commands[4]))
        before = branch_state(env)
        labels, mask = label_episode(7, commands, steps, states, 6, self.targets, overrides)
        np.testing.assert_array_equal(branch_state(env), before)
        np.testing.assert_array_equal(mask.sum(1), [6, 6, 2])
        self.assertFalse(labels[-1, 2:].any())

        # The ordinary single-step inference path must visit the same states.
        env.capture_images = True
        obs, _ = env.reset(seed=7)
        self.policy.reset()
        for command in commands:
            issued = self.policy.get_actions(obs)
            np.testing.assert_array_equal(issued, command)
            obs = env.step(issued)[0]
        np.testing.assert_array_equal(branch_state(env), states[-1])
        expert = LiftExpert(targets)
        expert.reset(resume_motion=True)
        previous = commands[-1]
        for label in labels[-1, :2]:
            expected = expert.act(env, previous)
            np.testing.assert_array_equal(targets.command(label, previous), expected)
            env.step(expected)
            previous = expected
        states[0][0] += .1
        with self.assertRaisesRegex(RuntimeError, "replay diverged"):
            label_episode(7, commands, steps, states, 6, self.targets, overrides)

    def test_decision_rendering_matches_full_rollouts(self):
        from so101.evaluation.rollouts import evaluate

        kwargs = dict(policy=self.policy, seeds=[1, 2], env_overrides=["max_steps=12"])
        full = evaluate(**kwargs)
        fast = evaluate(**kwargs, decision_frames=True)
        self.assertEqual(fast["episodes"], full["episodes"])
        self.assertEqual(self.policy.history.stride, 5)

    def test_resume_already_clear_hand(self):
        from so101.evaluation.rollouts import make_env
        from so101.expert.lift import LiftExpert

        env = make_env("lift")
        self.addCleanup(env.close)
        env.capture_images = False
        obs, _ = env.reset(seed=4)
        previous = obs["state"]["right_arm"]
        expert = LiftExpert(self.policy.history.targets)
        for _ in range(15):
            previous = expert.act(env, previous)
            env.step(previous)
        expert.reset(resume_motion=True)
        expert.act(env, previous)
        self.assertEqual(expert.phase, "approach")

    def test_recovery_windows_follow_real_actions_and_mask_the_terminal_chunk(self):
        from so101.evaluation.rollouts import make_env
        from so101.expert.branches import recovery_windows
        from so101.expert.lift import LiftExpert

        env = make_env("lift")
        self.addCleanup(env.close)
        env.capture_images = False
        obs, _ = env.reset(seed=4)
        expert = LiftExpert(self.policy.history.targets)
        windows, reason = recovery_windows(env, expert, obs["state"]["right_arm"], self.model, 2)
        self.assertEqual(reason, "success")
        self.assertTrue({"descend", "close", "lift", "hold"}.issubset(w[1] for w in windows))
        last, _, _, actions, mask = windows[-1]
        self.assertEqual(mask.sum(), env.steps - last)
        self.assertFalse(actions[~mask].any())
        for t, phase, inputs, labels, valid in windows:
            self.assertEqual(t % 5, 0)
            self.assertEqual(inputs["rgb"].shape, (2, 2, 3, 32, 32))
            self.assertEqual(set(inputs), {"rgb", "joints"})
            self.assertEqual(valid.sum(), min(6, env.steps - t))
            if phase == "close":
                self.assertLess(labels[0, 5], 0)

    def test_update_preserves_frozen_encoder_and_uses_all_corrections(self):
        import torch
        from so101.trainer.dagger import train_epoch

        self.actor.encoder.requires_grad_(False)
        frozen = {name: t.clone() for name, t in self.actor.encoder.state_dict().items()}
        optimizer = torch.optim.AdamW(self.actor.output.parameters(), lr=.001)
        old = self.actor.output.weight.detach().clone()
        inputs = {"rgb": np.zeros((2, 2, 3, 32, 32), np.uint8), "joints": np.zeros((3, 6), np.float32)}
        example = inputs, np.zeros((6, 6), np.float32), np.ones(6, bool)
        cfg = SimpleNamespace(batch_size=2, freeze_encoder=True)
        loss = train_epoch(self.actor, optimizer, [example] * 3, [example], cfg, np.random.default_rng(0), "cpu")
        self.assertTrue(np.isfinite(loss))
        self.assertEqual(optimizer.state[self.actor.output.weight]["step"], 3)
        self.assertFalse(torch.equal(old, self.actor.output.weight))
        for name, tensor in self.actor.encoder.state_dict().items():
            self.assertTrue(torch.equal(tensor, frozen[name]))
