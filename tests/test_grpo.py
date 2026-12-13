"""Exercise success-only grouped rollouts, unequal durations and zero-signal updates."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from so101.config import compose_run


@unittest.skipUnless(find_spec("torchrl"), "install the training extra")
class GRPOTest(unittest.TestCase):
    def setUp(self):
        import torch
        torch.manual_seed(42)
        torch.set_num_threads(2)
        self.cfg = compose_run("grpo").grpo

    def test_pilot_matches_ppo_validation_and_budget(self):
        ppo = compose_run("chunk_ppo").ppo
        self.assertEqual(self.cfg.updates * self.cfg.groups_per_update * self.cfg.group_size, 1600)
        self.assertEqual(self.cfg.evaluation_seed_start, ppo.evaluation_seed_start)
        self.assertEqual(self.cfg.evaluation_episodes, ppo.evaluation_episodes)

    def test_correction_statistics_separate_bias_from_variation(self):
        import torch
        from so101.trainer.grpo import correction_stats

        mean = torch.full((2, 6), .03)
        stats = correction_stats(mean, .03)
        self.assertAlmostEqual(stats["correction_rms_slew"], .03)
        self.assertAlmostEqual(stats["kl_from_zero_mean"], 3., places=5)
        self.assertEqual(stats["correction_centered_fraction"], 0.)
        mean[0].neg_()
        self.assertAlmostEqual(correction_stats(mean, .03)["correction_centered_fraction"], 1., places=6)
        self.assertEqual(correction_stats(mean.zero_(), .03)["correction_centered_fraction"], 0.)

    def test_standardization_is_frozen_and_portable(self):
        import torch
        from omegaconf import OmegaConf
        from so101.policy.actor import ChunkActor, ResidualActor, load_actor, save_actor

        model = dict(width=32, height=32, horizon=6, execute=5, history_stride=5,
                     previous_command=False, hidden=32, heads=4, layers=1, dropout=.1)
        targets = OmegaConf.to_container(compose_run("chunk_ppo").targets)
        actor = ResidualActor(ChunkActor(**model), targets, standardize_features=True).eval()
        rgb = torch.randint(256, (4, 2, 2, 3, 32, 32), dtype=torch.uint8)
        joints = torch.rand(4, 3, 6)
        joints[:, :, 0] = 0
        baseline, features = actor.plan(rgb, joints)
        actor.head[0].fit(features)
        torch.testing.assert_close(actor(rgb, joints), baseline, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(actor.head[0](features)).all())
        self.assertLess(float(actor.head[0](features).mean(0).abs().max()), 1e-4)
        torch.nn.init.normal_(actor.head[-1].weight, std=.01)
        resumed = ResidualActor(ChunkActor(**model), targets, standardize_features=True)
        resumed.head.load_state_dict(actor.head.state_dict())
        torch.testing.assert_close(actor.head(features), resumed.head(features), rtol=0, atol=0)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pt"
            save_actor(path, actor, "lift", model, targets)
            loaded, payload = load_actor(path, "cpu")
            self.assertEqual(payload["version"], 4)
            torch.testing.assert_close(loaded(rgb, joints), actor(rgb, joints), rtol=0, atol=0)

    def test_mixed_group_and_ties_with_unequal_lengths(self):
        import torch
        from tensordict import TensorDict
        from so101.trainer import grpo, residual

        rows = [dict(group=i // 4, reward=r) for i, r in enumerate([1, 0, 0, 0] + [0]*4 + [1]*4)]
        ids = torch.tensor([0, 1, 2, 3, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        head = torch.nn.Linear(3, 6)
        actor = SimpleNamespace(head=head)
        optimizer = torch.optim.Adam(head.parameters(), lr=1e-4)
        features = torch.rand(len(ids), 3)
        old = head(features).detach()
        action = old + .03 * torch.randn_like(old)
        batch = TensorDict(dict(trajectory=ids, features=features, old_mean=old, action=action,
                                action_log_prob=residual.log_prob(action, old, .03)), [len(ids)])
        train, stats = grpo.prepare(batch, rows, 4)
        self.assertEqual([stats[k] for k in ("mixed_groups", "all_failed_groups", "all_success_groups")], [1, 1, 1])
        self.assertEqual(len(train), 8)
        self.assertAlmostEqual(rows[0]["advantage"], np.sqrt(3), places=6)
        self.assertAlmostEqual(rows[1]["advantage"], -1/np.sqrt(3), places=6)
        self.assertEqual(rows[4]["advantage"], 0)
        self.assertEqual(rows[8]["advantage"], 0)
        for i in range(4):
            weights = train["advantage"][train["trajectory"] == i]
            self.assertAlmostEqual(float(weights.sum()) / len(train), rows[i]["advantage"]/4, places=6)
        self.assertAlmostEqual(float(residual.policy_loss(train, actor, self.cfg).detach()), 0, places=6)
        self.cfg.target_kl = 1e-12
        result = grpo.update(batch, rows, actor, optimizer, self.cfg)
        self.assertEqual(result["actor_steps"], 1)
        self.assertGreater(result["kl"], 0)
        before = head.weight.detach().clone()
        rows[0]["reward"] = 0
        # All tied, including a group with four successes. Even Adam momentum must stay fixed.
        result = grpo.update(batch, rows, actor, optimizer, self.cfg)
        self.assertEqual(result["actor_steps"], 0)
        self.assertAlmostEqual(result["reward"], 1/3)
        self.assertTrue(torch.equal(head.weight, before))
        self.assertEqual(int(optimizer.state[head.weight]["step"]), 1)

    def test_group_assignment_across_worker_waves(self):
        import torch
        from so101.trainer import grpo

        class Pool:
            count = 3
            observations = [None] * 3
            resets = []
            calls = []

            def reset_at(self, slots, seeds):
                self.resets.append(seeds)
                self.seeds = seeds
                self.depth = [0] * len(slots)
                for slot in slots:
                    self.observations[slot] = dict(rgb=np.zeros(1), joints=np.zeros(1))

            def step_at(self, slots, commands):
                self.calls.append(list(slots))
                replies = []
                for slot in slots:
                    self.depth[slot] += 1
                    done = self.depth[slot] == slot + 1
                    success = done and slot == 0
                    row = dict(completed=done, seed=self.seeds[slot], success=success)
                    replies.append(dict(controls=1, limited_axes=0, terminated=success,
                                        truncated=done and not success, episode=row, inputs=self.observations[slot]))
                return replies

        def sample(actor, current, device, std, execute):
            current["action"] = torch.zeros(len(current), 6)
            return current, current["action"].numpy()

        self.cfg.groups_per_update = 2
        pool = Pool()
        with patch.object(grpo.residual, "sample", sample):
            batch, episodes, controls, _ = grpo.collect(pool, None, self.cfg, "cpu", iter([11, 11, 22]).__next__, 5)
        self.assertEqual(pool.resets, [[11, 11, 11], [11, 22, 22], [22, 22]])
        self.assertEqual(pool.calls[:3], [[0, 1, 2], [1, 2], [2]])
        self.assertEqual(controls, 15)
        self.assertEqual(torch.bincount(batch["trajectory"]).tolist(), [1, 2, 3, 1, 2, 3, 1, 2])
        self.assertEqual([r["member"] for r in episodes], [0, 1, 2, 3]*2)
        self.assertEqual([r["reward"] for r in episodes], [1, 0, 0, 1, 0, 0, 1, 0])
        self.assertEqual(grpo.prepare(batch, episodes, 4)[1]["mixed_groups"], 2)

    def test_curriculum_filters_incomplete_duplicate_and_excluded_seeds(self):
        from so101.trainer.grpo import curriculum_seeds

        with TemporaryDirectory() as directory:
            path = Path(directory) / "episodes.jsonl"
            episodes = [
                (11, True, 1., True), (11, True, 2., True), (12, False, 2., True),
                (13, True, .99, True), (14, True, 3., True), (15, True, 0., False),
            ]
            path.write_text("".join(
                json.dumps(dict(seed=seed, completed=done, longest_hold_s=hold, height_crossing=crossed)) + "\n"
                for seed, done, hold, crossed in episodes
            ))
            self.assertEqual(curriculum_seeds(path, {14}), [11])
            self.assertEqual(curriculum_seeds(path, {14}, criterion="height_crossing"), [11, 13])

    def test_binary_simulator_path_and_dashboard(self):
        from so101.trainer.task import TrainingTask
        from so101.visualization.progress import load_progress
        settings = compose_run("training")
        model = dict(width=32, height=32, execute=5, history_stride=5)
        task = TrainingTask("lift", model, settings.targets, SimpleNamespace(success_only=True), ["max_steps=3"])
        self.addCleanup(task.close)
        with patch.object(task, "measurements", side_effect=AssertionError("critic state requested")):
            task.reset(42)
            self.assertNotIn("critic_state", task.inputs)
            critic, reward, term, trunc, info = task.step(np.zeros((5, 6)))
            self.assertEqual((critic, reward, term, trunc, info["controls"]), (None, 0., False, True, 3))
        with TemporaryDirectory() as directory:
            output = Path(directory)
            run = {"stage": "grpo", "task": "lift", "training": {"grpo": {"updates": 25}}}
            (output / "run.json").write_text(json.dumps(run))
            row = dict(algorithm="grpo", update=1, groups=16, mixed_groups=2, actor_steps=2)
            (output / "metrics.jsonl").write_text(json.dumps(row))
            report = load_progress([output])["runs"][0]
            self.assertEqual((report["stage"], report["budget"]), ("grpo", 25))
            self.assertEqual(report["metrics"][0]["mixed_groups"], 2)
