"""Deployment boundaries, supervision alignment and comparison controls."""
from importlib.util import find_spec
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf

from so101.actuator.targets import JointTargets
from so101.config import compose_run


@unittest.skipUnless(find_spec("torchrl"), "install the training extra")
class StudyTests(unittest.TestCase):
    def setUp(self):
        import torch
        torch.manual_seed(42)
        torch.set_num_threads(2)
        self.torch = torch
        self.targets = JointTargets(**compose_run("training").targets)
        self.model = dict(architecture="chunk", width=32, height=32, horizon=4, execute=2, history_stride=2,
                          hidden=32, heads=4, layers=1, dropout=0., command_conditioning="full",
                          action_representation="relative")

    def test_relative_fixed_anchor_and_hybrid(self):
        from so101.policy.chunks import ActionCodec
        torch = self.torch
        q = torch.zeros(1, 3, 6)
        q[:, -1] = .25
        values = torch.ones(1, 4, 6)
        for rep in ("absolute", "relative", "hybrid"):
            codec = ActionCodec(self.targets, dict(self.model, action_representation=rep))
            absolute = codec.decode(values, q)
            torch.testing.assert_close(codec.encode(absolute, q), values, atol=2e-6, rtol=0)
            if rep != "absolute":
                self.assertAlmostEqual(float(absolute[0, 3, 0]), .25 + 24 / 219.98, places=6)
                self.assertAlmostEqual(float(absolute[0, 0, 5]), .45 if rep == "relative" else 1., places=6)

    def test_training_matches_deployment_history_including_correction_prefix(self):
        from so101.data.demonstrations import Demonstration, DemonstrationDataset
        from so101.policy.observation import ObservationHistory
        q = np.arange(48, dtype=np.float32).reshape(8, 6) / 10
        a = q + 1
        demo = Demonstration(Path("x"), {"expert_start": 3}, q, a, "x")
        ds = DemonstrationDataset([demo], self.targets, (32, 32), history_stride=2, horizon=4)
        history = ObservationHistory(self.targets, (32, 32), 2)
        ds.video_cache[demo.directory] = np.stack([np.full((2, 3, 32, 32), t, np.uint8) for t in range(8)])
        self.assertEqual(len(ds), 5)
        for t in range(8):
            image = np.full((480, 640, 3), t, np.uint8)
            encoded = history.encode({"state": {"right_arm": q[t]}, "images": {"front": image, "wrist": image}})
            if t >= 3:
                item, labels, mask = ds[t-3]
                for k, value in item.items():
                    np.testing.assert_array_equal(value, encoded[k])
                np.testing.assert_array_equal(labels[0], self.targets.label(a[t]))
                self.assertEqual(mask.sum(), min(4, 8-t))
            history.previous_target = a[t]

    def test_ensemble_same_step_and_reset(self):
        from so101.policy.chunks import TemporalEnsemble
        from so101.policy.actor import InferencePolicy
        ensemble = TemporalEnsemble(3, 0.)
        for t, expected in enumerate((0, 5.5, 11., 21.)):
            np.testing.assert_allclose(ensemble.push(np.array([[t*10+i] for i in range(3)])), [expected])
        torch = self.torch

        class Stub(torch.nn.Module):
            def forward(self, rgb, joints):
                output = torch.zeros((1, 4, 6))
                output[:, 0] = 1.
                return output

        policy = InferencePolicy(Stub(), "lift", self.model, OmegaConf.to_container(compose_run("training").targets, resolve=True), "cpu")
        image = np.zeros((480, 640, 3), np.uint8)
        obs = {"prompt": "lift the cube", "images": {"front": image, "wrist": image},
               "state": {"right_arm": np.full(6, 20.)}}
        np.testing.assert_allclose(policy.get_actions(obs), 20 + self.targets.slew, atol=2e-5)
        # Second zero residual is relative to the original 20, not the first issued command.
        np.testing.assert_allclose(policy.get_actions(obs), 20, atol=2e-5)
        policy.configure(1, True)
        a = policy.get_actions(obs)
        policy.get_actions(obs)
        policy.reset()
        self.assertFalse(policy.ensemble.chunks)
        self.assertIsNone(policy.history.previous_target)
        np.testing.assert_array_equal(a, policy.get_actions(obs))

    def test_posterior_mask_and_export(self):
        from so101.policy.actor import ChunkActor, load_actor, save_actor
        from so101.trainer.heads import training_heads
        from scripts.dummy_eval import DummyPolicy, DummyPolicyConfig
        torch = self.torch
        stats = {k: {"mean": [0.]*6, "std": [.5]*6} for k in ("states", "actions")}
        model = dict(self.model, architecture="act", action_representation="absolute",
                     command_conditioning="none", statistics=stats,
                     act=dict(use_vae=True, latent_dim=8, encoder_layers=1, decoder_layers=1, posterior_layers=1))
        actor = ChunkActor(**model).eval()
        heads = training_heads(model, "stack", compose_run("training", ["auxiliary.enabled=true"]).auxiliary)
        posterior = heads["posterior"].eval()
        q = torch.randn(2, 3, 6)
        rgb = torch.randint(0, 256, (2, 2, 2, 3, 32, 32), dtype=torch.uint8)
        actions = torch.rand(2, 4, 6)
        mask = torch.tensor([[True, True, False, False]] * 2)
        torch.manual_seed(0)
        first = posterior(q[:, 1], actions, mask)
        actions = actions.clone()
        actions[:, 2:] += 100
        torch.manual_seed(0)
        second = posterior(q[:, 1], actions, mask)
        for a, b in zip(first, second):
            torch.testing.assert_close(a, b)
        predicted, maps, features = actor.predict(rgb, q, first[0])
        labels = dict(xy=torch.zeros(2, 3, 2), visible=torch.zeros(2, 3, dtype=torch.bool),
                      alignment=torch.zeros(2, 2), grasp=torch.ones(2))
        losses = heads["auxiliary"](maps, features, labels)
        self.assertEqual(float(losses["front"].detach()), 0)
        (predicted.mean() + first[1] + sum(losses.values())).backward()
        self.assertIsNotNone(posterior.cls.grad)
        reference = actor(rgb, q)
        rgb[:, 0] = 0
        q[:, [0, 2]] += 10
        torch.testing.assert_close(actor(rgb, q), reference)
        with TemporaryDirectory() as root:
            file = Path(root) / "stack.pt"
            save_actor(file, actor, "stack", model, OmegaConf.to_container(compose_run("training").targets, resolve=True))
            loaded, payload = load_actor(file, "cpu")
            self.assertEqual(payload["version"], 3)
            self.assertEqual(payload["observation"]["offsets"], [0])
            self.assertEqual(payload["normalization"]["statistics"], stats)
            self.assertFalse(any("posterior" in k or "auxiliary" in k for k in payload["actor"]))
            torch.testing.assert_close(loaded(rgb, q), reference)
            with patch.dict("os.environ", SO101_POLICY_DIR=root, SO101_POLICY_DEVICE="cpu"):
                policy = DummyPolicy(DummyPolicyConfig())
                image = np.zeros((480, 640, 3), np.uint8)
                obs = {"prompt": "stack the red cube on the green cube",
                       "state": {"right_arm": np.zeros(6)}, "images": {"front": image, "wrist": image}}
                result = policy.get_actions(obs)
                self.assertEqual(result.shape, (6,))
                policy.reset()
                np.testing.assert_array_equal(result, policy.get_actions(obs))

    def test_pre_action_geometry_and_visibility(self):
        from so101.data.demonstrations import Demonstration
        from so101.data.supervision import aligned_geometry, visible_labels
        initial = [0., 0., 0., 1., 0., 0., 0.]
        demo = Demonstration(Path("x"), {"reset": {"spawn": {"settled_pose": initial}}}, None, None, "x")
        rows = [dict(grasped=True, cube_pose=[i, 0, 0, 1, 0, 0, 0]) for i in (1, 2)]
        with patch("so101.data.supervision.diagnostics", return_value=rows):
            first, second = list(aligned_geometry(demo))
        self.assertFalse(first[1])
        np.testing.assert_allclose(first[0]["red"], [0, 0, .015])
        self.assertTrue(second[1])
        np.testing.assert_allclose(second[0]["red"], [1, 0, .015])
        rgb = np.zeros((2, 3, 32, 32), dtype=np.uint8)
        rgb[:, 0] = 255
        row = dict(xy=np.array([[.5, .5], [.5, .5], [-1, -1]]))
        np.testing.assert_array_equal(visible_labels(row, rgb)["visible"], [True, False, False])

    def test_split_repeats_and_correction_budget(self):
        from so101.data.demonstrations import Demonstration, DemonstrationDataset, VideoBatches, split_demos
        a = np.zeros((20, 6), np.float32)
        demos = [Demonstration(Path(str(i)), {"reset": {"seed": i//2}}, a, a, "x") for i in range(20)]
        assignments = []
        for seed in [42, 43, 44]:
            self.torch.manual_seed(seed)
            config = compose_run("training")
            train, val = split_demos(demos, .2, config.bc.split_seed)
            assignments.append([d.seed for d in val])
            self.assertFalse({d.seed for d in train} & {d.seed for d in val})
        self.assertEqual(assignments[0], assignments[1])
        self.assertEqual(assignments[0], assignments[2])
        demos[-1].metadata["expert_start"] = 10
        datasets = [DemonstrationDataset(group, self.targets, (32, 32)) for group in (demos[:-1], demos)]
        plain, mixed = [list(VideoBatches(d, 16, 42)) for d in datasets]
        self.assertEqual(list(map(len, plain)), list(map(len, mixed)))
        self.assertEqual(sum(idx >= len(datasets[0]) for batch in mixed for idx in batch), len(datasets[0])//4)

    def test_independent_checkpoint_scores(self):
        from so101.trainer.bc import selection_scores
        report = dict(task="stack", pickup_rate_by_300=.7, pickup_rate_by_225=.5, success_rate=.1,
                      grasp_rate=.8, supported_release_rate=.2, mean_stable_s=.01)
        a = selection_scores(report, 4.)
        b = selection_scores(dict(report, success_rate=.3, pickup_rate_by_300=.6), 1.)
        self.assertGreater(a["pickup"], b["pickup"])
        self.assertLess(a["task"], b["task"])

    def test_physical_reconstruction_and_limiter(self):
        from so101.evaluation.offline import physical_errors
        from so101.policy.chunks import ActionCodec
        torch = self.torch
        t = self.targets
        p = np.array([43., 32., 0., -11., 89., 10.], np.float32)
        q = torch.tensor(t.norm(p))[None, None].expand(1, 3, 6)
        u = []
        for change in (1, 1, -1, 1):
            previous = u[-1] if u else p
            u.append(t.demonstration(previous + change * t.slew, previous))
        y = torch.tensor(np.stack([t.label(a) for a in u]))[None]
        codec = ActionCodec(t, self.model)
        decoded = codec.decode(codec.encode(y, q), q)
        physical = (decoded.numpy()[0] + 1) * t.span / 2 + t.lower
        np.testing.assert_allclose(physical, u, atol=2e-5, rtol=0)
        raw = torch.tensor([[[1.]*6, [-1.]*6] * 2])
        errors = physical_errors(raw, y, torch.ones((1, 4), dtype=torch.bool), q, t)
        limited = []
        for row in raw[0]:
            limited.append(t.command(row.numpy(), limited[-1] if limited else p))
        np.testing.assert_allclose(errors["limited"][0].numpy(), np.abs(np.subtract(limited, u)), atol=3e-5)
        self.assertTrue(errors["clip"].all())

    def test_intervention_integrity(self):
        from so101.data.lerobot_download import verify_interventions
        with TemporaryDirectory() as folder:
            root = Path(folder)
            sha = hashlib.sha256(b"original").hexdigest()
            (root / "meta").write_bytes(b"original")
            (root / "SHA256SUMS").write_text(f"{sha}  meta\n")
            self.assertTrue(verify_interventions(root))
            (root / "meta").write_bytes(b"changed")
            with self.assertRaises(ValueError):
                verify_interventions(root)

    def test_interrupted_job_retry_and_immutable_outputs(self):
        from scripts import run_bc_study as study
        args = SimpleNamespace(dry_run=False, corrections=None)
        with TemporaryDirectory() as folder, patch.object(study, "runtime_info", return_value={}), \
                patch.object(study.subprocess, "check_output", return_value="revision"), \
                patch.object(study.subprocess, "run") as runner, patch("builtins.print"):
            root = Path(folder)
            output = root / "report.json"
            command = ["scripts/evaluate_policy.py", "--output", output]
            output.write_text("{}")
            with self.assertRaises(FileExistsError):
                study.run(args, root, "report", command)
            output.unlink()
            runner.side_effect = subprocess.CalledProcessError(1, ["test"])
            with self.assertRaises(subprocess.CalledProcessError):
                study.run(args, root, "report", command)
            self.assertEqual(json.loads((root / "report.job.json").read_text())["status"], "interrupted")
            runner.side_effect = lambda *a, **k: output.write_text("{}")
            study.run(args, root, "report", command)
            study.run(args, root, "report", command)
            self.assertEqual(runner.call_count, 2)
            with self.assertRaises(ValueError):
                study.run(args, root, "report", [*command, "--execute", 1])

    def test_vm_replay_uses_only_recordings_from_the_completed_job(self):
        from scripts import run_bc_study as study
        args = SimpleNamespace(dry_run=False)
        with TemporaryDirectory() as folder, patch.object(study, "diagnostic_seeds", return_value=[610005]):
            root = Path(folder)
            actor = root / "best.pt"
            actor.write_bytes(b"fixture")
            trace = root / "traces" / "lift-610005-current"
            trace.mkdir(parents=True)
            (root / "traces" / "lift-610005-interrupted").mkdir()
            execution = {"execute": 5}
            (trace / "episode.json").write_text(json.dumps(dict(reset=dict(seed=610005), execution=execution)))
            case = dict(seed=610005, pickup_by_300=True, reason="timeout", recording=str(trace))
            report = dict(task="lift", execution=execution, checkpoint_sha256=study.file_hash(actor), episodes=[case])
            (root / "diagnose.json").write_text(json.dumps(report))
            (root / "development.json").write_text(json.dumps(dict(episodes=[dict(case, pickup_by_300=False)])))

            def fake_run(args, folder, name, command, checkpoint):
                self.assertEqual(command[command.index("--output") + 2:], [trace])
                self.assertEqual("--physics" in command, name == "cuda-physics")
                first = {"issued": 10} if name == "cpu" else {}
                (folder / (name + ".json")).write_text(json.dumps(
                    dict(episodes=[dict(seed=610005, first_difference=first)])))

            with patch.object(study, "run", fake_run), patch("builtins.print"):
                study.replay(args, "lift", root, actor)
                actor.write_bytes(b"changed")
                with self.assertRaises(ValueError):
                    study.replay(args, "lift", root, actor)
            result = json.loads((root / "reproducibility.json").read_text())
            self.assertEqual(result["cpu"], {"610005": {"issued": 10}})
            self.assertEqual(result["cuda-physics"], {})
            self.assertEqual(result["historical_disagreements"]["pickup_by_300"], [610005])

    def test_freeze_validates_confirmation_and_blocks_changed_actor(self):
        from scripts import run_bc_study as study
        with TemporaryDirectory() as folder, patch.object(study, "evaluate") as evaluator:
            root = Path(folder)
            actor = root / "best_task.pt"
            self.torch.save({"task": "lift"}, actor)
            dataset = root / "dataset.json"
            dataset.write_text(json.dumps({"episodes": [{"seed": 620000}]}))
            args = SimpleNamespace(dry_run=False, stage="freeze", checkpoint=actor, study=root, tag="base")
            job = dict(status="complete", spec=dict(manifest=study.file_hash(dataset)))
            (root / "confirmation.job.json").write_text(json.dumps(job))
            report = dict(checkpoint_sha256=study.file_hash(actor), seed_exclusions={"verified": True},
                          episodes=[dict(seed=s) for s in range(620000, 620100)])
            path = root / "confirmation.json"
            path.write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                study.execute(args, "lift")
            report["episodes"] = [dict(seed=s) for s in range(620001, 620101)]
            path.write_text(json.dumps(report))
            study.execute(args, "lift")
            args.stage = "test"
            self.torch.save({"task": "lift", "edited": True}, actor)
            with self.assertRaises(ValueError):
                study.execute(args, "lift")
            evaluator.assert_not_called()

    def test_paired_comparisons_reject_handoffs_and_different_seeds(self):
        from scripts.compare_bc import compare
        from so101.evaluation.protocol import diagnostic_seeds
        self.assertEqual(len(set(diagnostic_seeds("lift"))), 12)
        self.assertEqual(len(set(diagnostic_seeds("stack"))), 13)
        report = dict(task="lift", seed_exclusions={"verified": True}, environment={}, total=1,
                      success_rate=0., wilson_95=[0., .8], pickup_rate_by_300=0., grasp_rate=0., contact_rate=0.,
                      episodes=[dict(seed=610005, reason="timeout", pickup_by_300=False)])
        with TemporaryDirectory() as folder:
            a, b = [Path(folder) / name for name in ("a.json", "b.json")]
            a.write_text(json.dumps(report))
            b.write_text(json.dumps(dict(report, success_rate=1., pickup_rate_by_300=1.,
                                         episodes=[dict(seed=610005, reason="success", pickup_by_300=True)])))
            self.assertEqual(compare([a, b])["runs"][1]["pickup_paired"]["difference_pp"], 100)
            for bad in (dict(report, handoff="height"), dict(report, episodes=[{"seed": 610006}])):
                b.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    compare([a, b])
