"""Residual PPO handoff, decision timing and episode logging."""
from collections import Counter
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np
from omegaconf import OmegaConf

from so101.config import compose_run


@unittest.skipUnless(find_spec("torchrl"), "install the training extra")
class ChunkPPOTest(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.settings = compose_run("chunk_ppo")
        self.targets = OmegaConf.to_container(self.settings.targets)
        self.model = dict(width=32, height=32, horizon=6, execute=5, history_stride=5,
                          previous_command=False, hidden=32, heads=4, layers=1, dropout=.1)

    def test_frozen_plan_cached_update_kl_stop_and_portable_checkpoint(self):
        import torch
        from tensordict import TensorDict
        from so101.policy.actor import ChunkActor, ResidualActor, load_actor, save_actor
        from so101.trainer.ppo import make_critic
        from so101.trainer.residual import sample, log_prob, update

        base = ChunkActor(**self.model).eval()
        policy = ResidualActor(base, self.targets).eval()
        rgb = torch.randint(256, (4, 2, 2, 3, 32, 32), dtype=torch.uint8)
        joints = torch.rand(4, 3, 6)
        with torch.no_grad():
            baseline = base(rgb, joints)
            torch.testing.assert_close(policy(rgb, joints), baseline, rtol=0, atol=0)
        config = self.settings.ppo
        config.batch_size = 2
        config.target_kl = 1e-12
        data = TensorDict({"rgb": rgb, "joints": joints, "critic_state": torch.rand(4, 8)}, [4])
        batch, commands = sample(policy, data, "cpu", config.residual_std, 5)
        self.assertNotIn("rgb", batch.keys())
        offset = batch["action"] * policy.units
        torch.testing.assert_close(torch.tensor(commands), baseline[:, :5] + offset[:, None])
        torch.testing.assert_close(batch["action_log_prob"],
                                   log_prob(batch["action"], policy.head(batch["features"]), config.residual_std))
        critic = make_critic(8, "cpu")
        batch["advantage"] = torch.tensor([[1.], [-1.], [2.], [-2.]])
        batch["state_value"] = torch.zeros(4, 1)
        batch["value_target"] = torch.rand(4, 1)
        optimizer = torch.optim.Adam([*policy.head.parameters(), *critic.parameters()], lr=1e-4)
        stats = update(batch, policy, critic, optimizer, config, False)
        self.assertEqual(stats["actor_steps"], 0)
        torch.testing.assert_close(policy(rgb, joints), baseline)
        stats = update(batch, policy, critic, optimizer, config, True)
        self.assertEqual(stats["actor_steps"], 1)
        self.assertEqual(stats["critic_steps"], 8)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in base.parameters()))
        self.assertFalse(torch.equal(policy(rgb, joints), baseline))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.pt"
            save_actor(path, policy, "lift", self.model, self.targets)
            loaded, payload = load_actor(path, "cpu")
            self.assertEqual(payload["version"], 3)
            torch.testing.assert_close(loaded(rgb, joints), policy(rgb, joints))

    def test_frozen_standalone_matches_zero_head(self):
        import torch
        from so101.policy.actor import ChunkActor, ResidualActor, load_actor, save_actor

        device = "cuda" if torch.cuda.is_available() else "cpu"
        actor = ChunkActor(**self.model)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            save_actor(path, actor, "lift", self.model, self.targets)
            frozen, _ = load_actor(path, device, freeze=True)
        self.assertFalse(any(p.requires_grad for p in frozen.parameters()))
        policy = ResidualActor(actor, self.targets).to(device).eval()
        rgb = torch.randint(256, (4, 2, 2, 3, 32, 32), dtype=torch.uint8, device=device)
        joints = torch.rand(4, 3, 6, device=device)
        with torch.inference_mode():
            torch.testing.assert_close(frozen(rgb, joints), policy(rgb, joints), rtol=0, atol=0)

    def test_rgb_layout_survives_worker_transfer(self):
        import pickle
        from so101.policy.observation import resize_views

        image = np.zeros((480, 640, 3), dtype=np.uint8)
        image[:, :, 1] = 17
        views = resize_views({"front": image, "wrist": image}, (192, 144))
        self.assertEqual(views.strides, pickle.loads(pickle.dumps(views)).strides)
        self.assertTrue(views.flags.c_contiguous)
        self.assertTrue((views[:, 1] == 17).all())

    def test_partial_timeout_bootstrap_and_terminal(self):
        import torch
        from tensordict import TensorDict
        from torchrl.modules import ValueOperator
        from torchrl.objectives.value import GAE
        from so101.trainer.ppo import calculate_advantage
        rollout = TensorDict({
            "critic_state": torch.zeros(3, 1, 1),
            "steps_to_next_obs": torch.tensor([[5], [2], [1]]),
            "next": {"critic_state": torch.ones(3, 1, 1) * 2,
                     "reward": torch.ones(3, 1, 1),
                     "done": torch.ones(3, 1, 1, dtype=torch.bool),
                     "terminated": torch.tensor([False, False, True]).view(3, 1, 1)}},
            batch_size=(3, 1))
        critic = ValueOperator(torch.nn.Identity(), in_keys=["critic_state"])
        gae = GAE(gamma=.5, lmbda=.97, value_network=None, vectorized=False)
        targets = calculate_advantage(rollout, critic, gae, "cpu")["value_target"]
        torch.testing.assert_close(targets.flatten(), torch.tensor([1.0625, 1.5, 1.]))

    def test_chunk_matches_individual_controls_and_short_timeout(self):
        from so101.trainer.task import TrainingTask
        config = SimpleNamespace(gamma=.9, shaping=.25, fall_penalty=.25)
        model = dict(self.model, execute=1)
        single = TrainingTask("lift", model, self.targets, config, ["max_steps=7"])
        chunk = TrainingTask("lift", self.model, self.targets, config, ["max_steps=7"])
        try:
            single.reset(42)
            chunk.reset(42)
            block = np.full((5, 6), .1, np.float32)
            for count in (5, 2):
                expected = sum(.9 ** i * single.step(block[i])[1] for i in range(count))
                critic, reward, terminated, truncated, info = chunk.step(block)
                self.assertAlmostEqual(reward, expected, places=6)
                self.assertEqual(info["controls"], count)
                self.assertFalse(terminated)
                self.assertEqual(truncated, count == 2)
                if count == 5:
                    for key in single.inputs:
                        np.testing.assert_allclose(chunk.inputs[key], single.inputs[key], atol=1e-5)
            self.assertEqual(chunk.episode()["steps"], 7)
            self.assertEqual(chunk.episode()["reason"], "timeout")
            chunk.reset(43)
            self.assertIsNone(chunk.episode())
            np.testing.assert_array_equal(*chunk.inputs["rgb"])
        finally:
            single.close()
            chunk.close()

    def test_successful_reference_records_events_inside_blocks(self):
        from itertools import chain, islice, repeat
        from so101.data.teleop_recorder import reference_actions
        from so101.trainer.task import TrainingTask

        reference = compose_run("lift_reference")
        task = TrainingTask("lift", self.model, self.targets, self.settings.ppo, [])
        self.addCleanup(task.close)
        task.reset(reference.seed)
        commands = chain(reference_actions(task.env, reference), repeat(reference.targets[-1]))
        while not task.env.done:
            task.step(np.stack([task.targets.norm(action) for action in islice(commands, task.execute)]))
        row = task.episode()
        self.assertEqual(row["stage"], "success")
        self.assertTrue(all(row[field] for field in ("contact", "grasped", "pickup", "height_crossing", "hold_1s")))
        self.assertEqual(row["longest_hold_s"], 3)
        self.assertLess(row["first_grasp_s"], row["first_pickup_s"])

    def test_training_log_counts_reached_milestones_and_interrupted_episodes(self):
        from so101.simulator.pickup import PickupTracker
        from so101.trainer.task import TrainingTask
        from so101.trainer.ppo import log_episodes, score
        from so101.visualization.progress import load_progress
        task = TrainingTask.__new__(TrainingTask)
        task.seed = 59
        task.env = SimpleNamespace(task="lift", steps=150, substeps=8, done=True,
                                   station=SimpleNamespace(scene=SimpleNamespace(physics_hz=240)))
        task.last_info = dict(step=150, reason="timeout", bottom_height_m=0., first_crossing_tick=400,
                              longest_hold_ticks=360)
        task.interrupts = Counter(speed=1)
        task.pickup = PickupTracker(240, task.last_info)
        for tick in range(1, 121):
            task.pickup.observe(dict(contact_jaws=["fixed", "moving"], grasped=True, bottom_height_m=.03), tick)
        row = task.episode()
        self.assertEqual(row["stage"], "hold_1s")
        self.assertEqual(row["first_pickup_s"], .5)
        self.assertTrue(row["grasped"] and row["pickup"] and row["height_crossing"])
        self.assertFalse(row["success"])
        with TemporaryDirectory() as directory:
            output = Path(directory)
            partial = dict(row, completed=False, reason="interrupted")
            entry = log_episodes(output, 5, [row, partial])
            self.assertEqual(entry["milestones"]["pickup"], 1)
            self.assertEqual(entry["stages"], {"hold_1s": 1})
            self.assertEqual(entry["interrupted"], 1)
            lines = (output / "episodes.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0]), dict(row, update=5))
            (output / "run.json").write_text(json.dumps(dict(task="lift", stage="ppo")))
            (output / "metrics.jsonl").write_text(json.dumps(dict(update=5, **entry)))
            (output / "best.json").write_text(json.dumps(dict(update=0, metric="success_rate", value=0)))
            run = load_progress([output])["runs"][0]
            self.assertEqual(run["best"]["step"], 0)
            self.assertEqual(run["metrics"][0]["milestones"]["grasped"], 1)
        self.assertGreater(score(dict(success_rate=0, hold_1s_rate=.1)),
                           score(dict(success_rate=0, pickup_rate_by_300=.5)))

    def test_parallel_validation_resets_after_partial_block(self):
        import torch
        from so101.evaluation.rollouts import evaluate
        from so101.policy.actor import InferencePolicy

        class Stub(torch.nn.Module):
            def forward(self, rgb, joints):
                return torch.zeros(len(rgb), 6, 6)

        for stride in (5, 2):
            policy = InferencePolicy(Stub(), "lift", dict(self.model, history_stride=stride), self.targets, "cpu")
            serial = evaluate(policy, [3, 5, 7], ["max_steps=7"])
            parallel = evaluate(policy, [3, 5, 7], ["max_steps=7"], workers=2)
            self.assertEqual(serial["episodes"], parallel["episodes"])
