"""Regression cases for measured-pose decoding, real window masks and study selection."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf

from so101.actuator.targets import JointTargets
from so101.config import compose_run


@unittest.skipUnless(find_spec("torchrl"), "install the training extra")
class MixedBCTest(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(2)
        self.torch = torch
        self.bounds = OmegaConf.to_container(compose_run("training").targets)
        self.targets = JointTargets(**self.bounds)
        self.model = dict(architecture="chunk", width=32, height=32, horizon=4, execute=2, history_stride=5,
                          hidden=32, heads=4, layers=1, dropout=0., command_conditioning="none",
                          action_representation="measured_relative")

    def test_roundtrip_lag_obstructed_grip_and_masked_gradient(self):
        from so101.policy.chunks import ActionCodec
        from so101.trainer.bc import chunk_loss
        torch = self.torch
        q = torch.tensor([[[0.]*6, [1.01, -.95, .7, .4, .5, -.52], [-.98, 0., 0., 0., 0., -.84]]])
        truth = q[:, -1:].repeat(1, 4, 1)
        codec = ActionCodec(self.targets, self.model)
        residual = codec.encode(truth, q)
        self.assertAlmostEqual(float(residual[0, 0, 0]), -1.99, places=5)
        torch.testing.assert_close(residual[..., -1], truth[..., -1])
        q[:, -1] = 0  # Decoding anchor is the pre-action measurement.
        torch.testing.assert_close(codec.decode(residual, q), truth)
        prediction = (residual + .2).requires_grad_()
        loss = chunk_loss(codec.decode(prediction, q), truth, torch.tensor([[True, True, False, False]]))
        loss.backward()
        self.assertAlmostEqual(float(loss.detach()), .2, places=6)
        self.assertTrue(prediction.grad[:, :2].abs().min() > 0)
        self.assertEqual(prediction.grad[:, 2:].count_nonzero(), 0)

    def test_linear_heads_and_export(self):
        from so101.policy.actor import ChunkActor, save_actor, load_actor
        torch = self.torch
        x = torch.zeros(1, 2, 2, 3, 32, 32)
        joints = torch.zeros(1, 3, 6)
        with TemporaryDirectory() as tmp:
            for representation in ("linear_absolute", "measured_relative", "absolute", "hybrid", "relative"):
                model = dict(self.model, action_representation=representation)
                actor = ChunkActor(**model).eval()
                with torch.no_grad():
                    actor.output.weight.zero_()
                    actor.output.bias.fill_(2.)
                    path = Path(tmp) / "policy.pt"
                    save_actor(path, actor, "lift", model, self.bounds)
                    loaded, config = load_actor(path, "cpu")
                    self.assertEqual(config["model"]["action_representation"], representation)
                    output = loaded(x, joints)
                    torch.testing.assert_close(output, actor(x, joints))
                    arm = 2. if representation in ("linear_absolute", "measured_relative") else np.tanh(2.)
                    self.assertAlmostEqual(float(output[0, 0, 0]), arm, places=6)
                    self.assertAlmostEqual(float(output[0, 0, 5]), np.tanh(2.), places=6)

    def test_measured_reference_is_fixed_during_execution_and_reset(self):
        from so101.policy.actor import InferencePolicy
        torch = self.torch

        class Stub(torch.nn.Module):
            def forward(self, rgb, joints):
                deltas = torch.zeros(1, 4, 6)
                deltas[:, 0, :5] = .5
                deltas[..., 5] = -.84  # 8% opening
                return deltas

        policy = InferencePolicy(Stub(), "lift", self.model, self.bounds, "cpu")
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        obs = dict(prompt="lift the cube", images=dict(front=rgb, wrist=rgb),
                   state=dict(right_arm=np.array([20.] * 5 + [24.])))
        policy.observe_expert(obs, np.array([21.] * 5 + [8.]))
        first = policy.get_actions(obs)
        np.testing.assert_allclose(first, [24, 25, 25, 24, 24, 8], atol=2e-5)
        obs["state"]["right_arm"] = np.array([35.] * 5 + [24.])
        second = policy.get_actions(obs)
        # Second proposal returns to 20, then the limiter applies against the issued first step.
        np.testing.assert_allclose(second, [21]*5 + [8], atol=2e-5)
        np.testing.assert_allclose(policy.history.previous_target, second)
        policy.reset()
        self.assertFalse(policy.pending)
        self.assertIsNone(policy.history.previous_target)
        np.testing.assert_allclose(policy.get_actions(obs), [38, 39, 39, 38, 38, 14], atol=2e-5)

    def test_edit_invalidates_start_history_and_future_suffix(self):
        from so101.data.demonstrations import Demonstration, DemonstrationDataset
        from so101.data.real_demos import clean_lengths
        edited = [False]*10 + [True] + [False]*8
        history = [False]*11 + [True]*5 + [False]*3
        with self.assertRaises(ValueError):
            clean_lengths(edited, [False]*19, 5)
        valid = clean_lengths(edited, history, 5)
        np.testing.assert_array_equal(valid[8:], [2, 1] + [0]*6 + [3, 2, 1])
        states = np.arange(19, dtype=np.float32)[:, None].repeat(6, axis=1)
        demo = Demonstration(Path("episode"), {}, states, states + 1, "digest", valid_lengths=valid)
        ds = DemonstrationDataset([demo], self.targets, (32, 32), history_stride=5, horizon=4)
        ds.video_cache[demo.directory] = np.broadcast_to(np.arange(19, dtype=np.uint8)[:, None, None, None, None],
                                                       (19, 2, 3, 32, 32))
        self.assertEqual(len(ds), 13)
        _, labels, mask = ds[8]
        np.testing.assert_array_equal(mask, [1, 1, 0, 0])
        self.assertFalse(labels[2:].any())
        inputs, _, mask = ds[10]
        np.testing.assert_array_equal(inputs["rgb"][:, 0, 0, 0, 0], [11, 16])
        np.testing.assert_allclose(inputs["joints"][2], self.targets.norm(demo.actions[15]))
        np.testing.assert_array_equal(mask, [1, 1, 1, 0])

    def test_real_split_is_by_episode_and_masks_are_auditable(self):
        from so101.data.real_demos import real_split
        from so101.data.demonstrations import Demonstration
        demos = [Demonstration(Path(str(i)), {"modified": [0]}, None, None, "release",
                               valid_lengths=np.array([0, 0, 2, 1])) for i in range(10)]
        train, val, audit = real_split(demos, .2, 42, 2)
        self.assertEqual((len(train), len(val)), (8, 2))
        self.assertFalse({d.directory for d in train} & {d.directory for d in val})
        self.assertEqual(audit, real_split(demos, .2, 42, 2)[2])
        self.assertEqual(audit["episodes"][0]["length_histogram"], [2, 1, 1])

    def test_motion_audit_excludes_edits_and_never_shifts_labels(self):
        from so101.data.real_demos import motion_timing
        x = np.random.default_rng(42).normal(size=(40, 6))
        demo = SimpleNamespace(actions=x.copy(), states=np.roll(x, 3, axis=0),
                               valid_lengths=np.arange(40, 0, -1))
        demo.valid_lengths[:10] = 0
        demo.states[:10] = 1000
        report = motion_timing([demo])
        self.assertEqual(report["starts"], 23)
        self.assertEqual(report["peak_lag"], [3]*6)
        np.testing.assert_array_equal(demo.actions, x)

    @unittest.skipUnless(find_spec("duckdb"), "install the lerobot-data extra")
    def test_pinned_release_if_staged(self):
        from so101.data.real_demos import load_real_demos, real_split
        root = Path(__file__).resolve().parents[1] / "dataset/lerobot-v3-real-bc-v1/real"
        if not all((root / t / "repairs.parquet").exists() for t in ("lift", "stack")):
            self.skipTest("both real collections are needed for the integration check")
        for task, expected in (("lift", (6839, 1605, 6491)), ("stack", (18000, 4834, 18074))):
            demos = load_real_demos(root / task, task, self.targets, 5)
            train, val, audit = real_split(demos, .2, 42, 30)
            self.assertEqual((sum(np.count_nonzero(d.valid_lengths) for d in train),
                              sum(np.count_nonzero(d.valid_lengths) for d in val),
                              sum(r["full"] for r in audit["episodes"])), expected)

    def test_public_dashboard_preserves_separate_domain_counts_and_losses(self):
        from so101.visualization.artifacts import load_progress
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = {"stage": "bc", "task": "lift", "training": {"bc": {"architecture": "chunk"},
                   "chunk": {"action_representation": "measured_relative"}}}
            (root / "run.json").write_text(json.dumps(run))
            (root / "metrics.jsonl").write_text(json.dumps(dict(epoch=1, validation_l1=.2,
                                                                real_validation_l1=.3, real_starts=8)))
            real = dict(fraction=.25, episodes=[dict(split="train", eligible=12, full=5, modified=[2])])
            (root / "dataset.json").write_text(json.dumps(dict(episodes=[], real=real)))
            probe = {"groups": {"all": {"1": {"starts": 6}}}}
            (root / "offline-001.json").write_text(json.dumps(dict(train={}, validation={}, real_validation=probe)))
            data = load_progress([root])
            self.assertEqual(data["warnings"], [])
            item, = data["runs"]
            self.assertEqual(item["dataset"]["real_train_eligible"], 12)
            self.assertNotIn("modified", json.dumps(data))
            self.assertEqual(item["metrics"][0]["real_validation_l1"], .3)
            self.assertEqual(data["offline"][0]["split"], "real_validation")

    def test_mixed_schedule_matches_sim_including_partial_batches_and_resume(self):
        from so101.data.real_demos import MixedBatches
        from so101.data.demonstrations import VideoBatches
        data = SimpleNamespace(episode_offsets=[0, 17, 43, 61, 93, 107, 125],
                               phase_weights=[1.]*125, demos=[SimpleNamespace(metadata={})]*6)
        def sampler(fraction):
            return MixedBatches(VideoBatches(data, 32, 42), 125, 53, fraction, 42)
        sim = list(sampler(0))
        for fraction in (.25, .5):
            mixed = sampler(fraction)
            first = list(mixed)
            self.assertEqual([len(x) for x in sim], [len(x) for x in first])
            self.assertEqual(mixed.samples["real_starts"], int(125*fraction))
            for batch, base in zip(first, sim):
                if len(batch) == 32:
                    self.assertEqual(sum(i >= 125 for i in batch), int(32*fraction))
                self.assertTrue(all(125 <= i < 178 or i == j for i, j in zip(batch, base)))
            resumed = sampler(fraction)
            resumed.generator.set_state(mixed.generator.get_state())
            mixed.epoch = resumed.epoch = 2
            self.assertEqual(list(mixed), list(resumed))

    def test_automatic_selection_and_tie_break_are_frozen(self):
        from scripts import run_mixed_bc as study
        with TemporaryDirectory() as tmp:
            args = SimpleNamespace(study=Path(tmp), dry_run=False)
            reports = {}
            for variant, height in zip(study.MIXES, (.1, .2, .2)):
                directory = args.study / variant
                directory.mkdir()
                reports[variant] = directory / "development.json"
                checkpoint = directory / "best.pt"
                checkpoint.write_bytes(variant.encode())
                report = dict(task="lift", total=100, seed_exclusions={"verified": True}, environment={},
                              height_success_rate_by_300=height, success_rate=0., wilson_95=[0., .04],
                              pickup_rate_by_300=.3, grasp_rate=.4, contact_rate=.6,
                              checkpoint_sha256=study.file_hash(checkpoint),
                              episodes=[dict(seed=610000+i, height_success_by_300=i < 100*height,
                                             reason="timeout", pickup_by_300=i < 30) for i in range(100)])
                reports[variant].write_text(json.dumps(report))
            self.assertEqual(study.choose_mix(args, "lift", reports), "M1")
            data = json.loads((args.study / "lift-mix-comparison.json").read_text())
            self.assertEqual(data["runs"][1]["height_paired"]["gains"], 10)
            reports["M2"].write_text(json.dumps(dict(report, height_success_rate_by_300=.5)))
            with self.assertRaisesRegex(ValueError, "evidence changed"):
                study.choose_mix(args, "lift", reports)

    def test_launcher_pins_same_mix_and_avoids_test_seeds(self):
        from scripts import run_mixed_bc as study
        args = SimpleNamespace(study=Path("tmp"), data=Path("sim"), real_data=Path("real"),
                               dry_run=True, mix_only=False, repeats=False)
        with patch.object(study, "choose_mix", side_effect=["M1", "M2"]), patch.object(study, "run") as run, \
                patch.object(study, "evaluate") as evaluate:
            study.study(args, ["lift", "stack"])
        commands = [c.args[3] for c in run.call_args_list if c.args[2] == "training"]
        self.assertEqual(len(commands), 10)
        for cmd in commands[6:]:
            lift = cmd[cmd.index("--task")+1] == "lift"
            self.assertEqual(cmd[cmd.index("--real-fraction")+1], .25 if lift else .5)
            self.assertIn("chunk.command_conditioning=" + ("none" if lift else "full"), cmd)
        self.assertEqual([c.args[3] for c in evaluate.call_args_list].count("development"), 10)
        self.assertNotIn("700000", str(evaluate.call_args_list))
