"""Run with PYTHONPATH=src scripts/h0/.venv/bin/python -m unittest discover -s tests -p test_h0.py."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("lerobot"), "use the isolated H0 environment")
class H0Test(unittest.TestCase):
    def setUp(self):
        import torch
        from omegaconf import OmegaConf
        from so101.config import compose_run
        from so101.data.demonstrations import Demonstration
        from so101.policy.lerobot_act import act_config

        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.torch = torch
        self.targets = OmegaConf.to_container(compose_run("training").targets)
        self.cfg = act_config((64, 48), "cpu")
        self.cfg.pretrained_backbone_weights = None
        self.cfg.dim_model, self.cfg.dim_feedforward = 32, 64
        self.cfg.n_encoder_layers = self.cfg.n_vae_encoder_layers = 1
        self.cfg.chunk_size = self.cfg.n_action_steps = 4
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.demos = []
        for offset in (0, 10):
            actions = np.tile(np.arange(3, dtype=np.float32)[:, None] + offset, (1, 6))
            self.demos.append(Demonstration(self.folder / str(offset), {"phases": ["approach"] * 3},
                                            actions + 1, actions, "test"))
        rgb = np.zeros((3, 2, 3, 48, 64), np.uint8)
        rgb[:, 1] = 255
        decode = patch("so101.data.demonstrations.DemonstrationDataset.decode_video", return_value=rgb)
        decode.start()
        self.addCleanup(decode.stop)

    def test_padding_reset_and_stats(self):
        from so101.data.h0 import ACTFrames, training_stats
        from so101.policy.lerobot_act import CAMERAS

        frames = ACTFrames(self.demos, (64, 48), 4)
        ids = self.torch.tensor([1, 2, 3])
        batch = frames.batch(ids, "cpu")
        self.assertEqual(batch["action"][:, :, 0].tolist(), [[1, 2, 2, 2], [2]*4, [10, 11, 12, 12]])
        self.assertEqual(batch["action_is_pad"].tolist(),
                         [[False, False, True, True], [False, True, True, True], [False, False, False, True]])
        self.assertEqual(frames.previous(ids)[:, 0].tolist(), [0, 1, 11])
        self.assertEqual([batch[k].mean().item() for k in CAMERAS], [0, 1])
        stats = training_stats(self.demos[:1])
        self.assertEqual(stats["action"]["mean"].tolist(), [1]*6)
        self.assertEqual(stats["observation.state"]["mean"].tolist(), [2]*6)

    def test_full_resolution_rgb_stays_in_host_memory(self):
        from so101.data.h0 import ACTFrames

        rgb = np.random.default_rng(42).integers(256, size=(6, 2, 3, 480, 640), dtype=np.uint8)
        with patch("numpy.memmap", side_effect=AssertionError("unexpected file mapping")), \
                patch("so101.data.demonstrations.DemonstrationDataset.decode_video",
                      side_effect=[rgb[:3], rgb[3:]]) as decode:
            frames = ACTFrames(self.demos, (640, 480), 4, split="validation")
            frames.batch(self.torch.tensor([5, 0, 3, 0]), "cpu")
            self.assertEqual(decode.call_count, 2)
        self.assertEqual(frames.rgb.device.type, "cpu")
        self.assertEqual(frames.rgb.dtype, self.torch.uint8)
        np.testing.assert_array_equal(frames.rgb.numpy(), rgb)

    def test_ram_and_disk_budgets_are_independent(self):
        from so101.trainer import h0

        # Model the full Stack splits without actually allocating 24.4 GiB.
        demos = [SimpleNamespace(actions=range(n)) for n in (11507, 2681)]
        disk = SimpleNamespace(free=20 * h0.GIB)
        with patch.object(h0.shutil, "disk_usage", return_value=disk), \
                patch.object(h0, "available_ram", return_value=90 * h0.GIB) as ram:
            h0.check_resources(self.folder, demos, (640, 480))
            ram.return_value = 28 * h0.GIB
            with self.assertRaisesRegex(MemoryError, "28.4 GiB"):
                h0.check_resources(self.folder, demos, (640, 480))
            ram.return_value = 90 * h0.GIB
            disk.free = 2 * h0.GIB
            with self.assertRaisesRegex(OSError, "checkpoints"):
                h0.check_resources(self.folder, demos, (640, 480))

    def test_ram_check_respects_container_limit(self):
        from so101.trainer.h0 import available_ram, GIB

        info = self.folder / "meminfo"
        self.assertIsNone(available_ram(info, self.folder))
        info.write_text(f"MemAvailable: {90 * 1024**2} kB\n")
        (self.folder / "memory.max").write_text("max\n")
        self.assertEqual(available_ram(info, self.folder), 90 * GIB)
        (self.folder / "memory.max").write_text(str(32 * GIB))
        (self.folder / "memory.current").write_text(str(6 * GIB))
        self.assertEqual(available_ram(info, self.folder), 26 * GIB)

    def test_cap_study_uses_separate_training_and_evaluation_settings(self):
        from so101.trainer.h0 import overrides
        from so101.data.h0 import load_splits

        self.assertEqual(overrides({"smoke": False}), [])
        self.assertEqual(overrides({"smoke": True, "cap_demos": 2}),
                         ["+lift_object=shampoo_cap", "max_steps=3"])
        for i, demo in enumerate(self.demos):
            demo.metadata.update(prepared=True, controller="cap_ik_v2", criterion="hold",
                                 reset={"seed": 910000+i, "spawn": {"specimen": "shampoo_cap"}},
                                 config={}, source="bc_replay", outcome="success")
        with patch("so101.data.h0.load_sim_demos", return_value=self.demos), \
                patch("so101.data.h0.prepare_split", side_effect=lambda group, *args: group):
            args = self.folder, "lift", None, (640, 480), self.folder
            train, val, _ = load_splits(*args, cap_demos=2)
            self.assertNotEqual(train[0].seed, val[0].seed)
            self.demos[0].metadata["reset"]["spawn"]["specimen"] = "red_cube"
            with self.assertRaisesRegex(ValueError, "shampoo cap"):
                load_splits(*args, cap_demos=2)

    def test_official_loss_and_console_round_trip(self):
        from lerobot.policies.act.modeling_act import ACTPolicy
        from lerobot.policies.act.processor_act import make_act_pre_post_processors
        from so101.data.h0 import ACTFrames, training_stats
        from so101.policy.lerobot_act import console_policy, load_h0
        from so101.policy.observation import PROMPTS
        from so101.trainer.h0 import export_checkpoint

        torch = self.torch
        model = ACTPolicy(self.cfg)
        pre, post = make_act_pre_post_processors(self.cfg, training_stats(self.demos))
        frames = ACTFrames(self.demos, (64, 48), 4)
        batch = pre(frames.batch(torch.tensor([0, 2]), "cpu"))
        torch.manual_seed(7)
        loss, parts = model(batch)
        self.assertAlmostEqual(loss.item(), parts["l1_loss"] + 10 * parts["kld_loss"], places=4)
        batch["action"][batch["action_is_pad"]] = 500.
        torch.manual_seed(7)
        self.assertTrue(torch.allclose(loss, model(batch)[0]))
        for task in ("lift", "stack"):
            obs = {"prompt": PROMPTS[task], "state": {"right_arm": np.ones(6, np.float32)},
                   "images": {"front": np.zeros((480, 640, 3), np.uint8),
                              "wrist": np.full((480, 640, 3), 255, np.uint8)}}
            run = {"task": task, "config_sha256": "test", "training": {"targets": self.targets}}
            export_checkpoint(self.folder, model, pre, post, run, 1)
            policy = load_h0(self.folder, "cpu")
            original = console_policy(model, pre, post, task, self.targets)
            first = policy.get_actions(obs)
            np.testing.assert_allclose(first, original.get_actions(obs), atol=1e-4)
            reference = post(model.predict_action_chunk({k: batch[k][:1] for k in self.cfg.input_features}))
            ref = np.stack([policy.history.targets.norm(a) for a in reference[0].numpy()])
            np.testing.assert_allclose(policy.chunk, ref, atol=1e-5)
            self.assertEqual(len(policy.pending), 3)
            policy.reset()
            self.assertIsNone(policy.history.previous_target)
            self.assertFalse(policy.pending)
            np.testing.assert_allclose(policy.get_actions(obs), first)
            with self.assertRaises(ValueError):
                policy.get_actions(dict(obs, prompt="wrong task"))

    def test_interrupted_training_resumes_at_next_update(self):
        from so101.trainer import h0
        recipe = dict(batch_size=2, updates_per_epoch=1, epochs=2, evaluation_epochs=[2], smoke=True)
        run = dict(seed=42, task="lift", training={"targets": self.targets, "bc": recipe}, config_sha256="test")
        args = (self.folder, run, self.cfg, self.demos, self.demos[:1], (64, 48))
        report = dict(task="lift", success_rate=0., pickup_rate_by_300=.5, pickup_rate_by_225=.1,
                      grasp_rate=.6, height_success_rate_by_300=.4, mean_hold_s=.1,
                      checkpoint="checkpoint-000002", checkpoint_sha256="test")
        train = h0.train_block

        def interrupt(*params):
            if params[-2] == 1:
                raise InterruptedError
            return train(*params)

        with patch.object(h0, "snapshot"), patch.object(h0, "rollouts", return_value=report):
            with patch.object(h0, "train_block", side_effect=interrupt), self.assertRaises(InterruptedError):
                h0.fit(*args, None)
            state = self.torch.load(self.folder / "resume.pt", weights_only=True)
            self.assertEqual(len(state["history"]), 1)
            with patch.object(h0, "train_block", wraps=train) as calls:
                best = h0.fit(*args, state)
                self.assertEqual(calls.call_count, 1)
            self.assertEqual(best["study"]["value"], .4)
            self.assertEqual(best["task"]["value"], 0.)
            self.assertEqual(best["pickup"]["value"], .5)
            self.assertEqual(len((self.folder / "metrics.jsonl").read_text().splitlines()), 2)
