"""Regression tests for the first stable placement experiment and shared warm start."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("torchrl"), "install the training extra")
class SegmentStudyTest(unittest.TestCase):
    def test_relaxed_metric_requires_continuous_released_dwell(self):
        from so101.evaluation.placement import RelaxedPlacement
        info = dict(had_red_grasp=True, released=True, red_supported_by_green=True, green_supported_by_table=True,
                    stable=True, object_centers_m=dict(red=[0,0,.03], green=[0,0,.01]), center_offset_m=.010)
        for reset in (dict(center_offset_m=.01001), dict(stable=False), dict(released=False),
                      dict(had_red_grasp=False), dict(red_supported_by_green=False), dict(green_supported_by_table=False)):
            metric = RelaxedPlacement(120)
            for tick in range(1,120):
                metric.observe(info, tick)
            metric.observe(dict(info, **reset), 120)
            for tick in range(121,240):
                metric.observe(info, tick)
            self.assertFalse(metric.reached)
            metric.observe(info, 240)
            metric.observe(dict(info, **reset), 241)
            self.assertTrue(metric.reached)

    def setUp(self):
        import torch
        from so101.actuator.targets import JointTargets
        from so101.config import compose_run
        torch.set_num_threads(2)
        self.targets = JointTargets(**compose_run("training").targets)
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)

    def test_only_training_cuts_and_no_future_removal_targets(self):
        from so101.data.demonstrations import Demonstration, DemonstrationDataset
        from so101.data.segments import placement_schedule
        name = "stack-41-9ev_nyx8"
        q = np.zeros((379, 6), np.float32)
        d = Demonstration(self.path/name, {}, q, q.copy(), "sha")
        d.actions[187:, 1] = 50
        a = SimpleNamespace(phases=np.full(len(q), "carry", dtype="<U8"), summary=dict(event_frame=100))
        entries = {name: {}}
        starts, weights = placement_schedule([d], [a], entries)
        self.assertEqual(entries[name]["used_steps"], 187)
        self.assertTrue((starts[:187] > 0).all())
        self.assertFalse(starts[187:].any())
        ds = DemonstrationDataset([d], self.targets, (16,16), horizon=30, target_weights=weights)
        ds.video_frames = lambda _: np.zeros((379,2,3,16,16), np.uint8)
        _, y, mask, w = ds[177]
        self.assertEqual(mask.sum(), 10)
        np.testing.assert_array_equal(w, mask)
        self.assertFalse(y[10:].any())
        with self.assertRaises(ValueError):
            ds[187]
        d.directory = self.path / "stack-10-rxfs0lew"
        with self.assertRaises(ValueError):
            placement_schedule([d], [a], entries)

    def test_segment_schedule_matches_d1_budget_and_excludes_all_tails(self):
        import torch
        from so101.data.demonstrations import VideoBatches
        from so101.data.segments import SegmentBatches, cuts
        rows = [r for r in cuts().values() if r["split"] == "train"]
        lengths = [int(r["timed_input_frames"]) for r in rows]
        masks = [np.arange(n) < int(r["timed_first_placement_stop_exclusive"]) for r,n in zip(rows,lengths)]
        weights = torch.tensor(np.concatenate(masks), dtype=torch.float64)
        self.assertEqual(len(lengths), 40)
        self.assertEqual(len(weights)-int(weights.sum()), 777)
        dataset = SimpleNamespace(episode_offsets=[0,*map(int,np.cumsum(lengths))],
                                  phase_weights=np.ones(sum(lengths)), demos=[SimpleNamespace(metadata={})]*40)
        base = VideoBatches(dataset, 32, 42)
        s = SegmentBatches(VideoBatches(dataset,32,42), weights, 1434, 42)
        updates = 0
        for epoch in range(1,21):
            s.epoch = epoch
            reference = list(base)
            batches = list(s)
            self.assertEqual(list(map(len,reference)), list(map(len,batches)))
            indices = np.concatenate(batches)
            self.assertTrue(np.all(np.concatenate(masks)[indices[indices<len(weights)]]))
            self.assertEqual((indices >= len(weights)).sum(), 1356)
            self.assertEqual(s.samples["segment_starts"], 1356)
            updates += len(batches)
        self.assertEqual(updates, 7291)

    def test_segment_lineage_checksum_and_real_predecessors(self):
        from so101.data.demonstrations import DemonstrationDataset
        from so101.data.segments import load_extra, RAW_CHECKSUM, file_hash
        name = "stack-16-oesvjnws"
        parent = SimpleNamespace(directory=Path(name), seed=16)
        n = 171
        states = np.zeros((n,6), dtype=np.float32)
        states[:,0] = np.arange(n)*.1
        actions = []
        prev = states[0]
        for row in states:
            prev = self.targets.demonstration(row + 1, prev)
            actions.append(prev)
        file = self.path/"example.npz"
        np.savez(file, actions=actions, states=states, initial=states[0])
        video = file.with_suffix(".npy")
        np.save(video, np.zeros((n,2,3,16,16), np.uint8))
        r = dict(parent=name, seed=16, source="secondary", start=561, context=5, steps=n,
                 max_offset_mm=3.98, pickup_tick=614, file=file.name,
                 sha256=file_hash(file), rgb_sha256=file_hash(video))
        path = self.path/"extras.json"
        path.write_text(json.dumps(dict(version=1, archive_sha256=RAW_CHECKSUM, size=[16,16], candidates=[r])))
        args = path, self.targets, (16,16), [parent]
        demos, _ = load_extra(*args, [])
        ds = DemonstrationDataset(demos, self.targets, (16,16), history_stride=5, horizon=30)
        self.assertEqual(len(ds), n-5)
        inputs = ds[0][0]
        np.testing.assert_allclose(inputs["joints"][0], self.targets.norm(states[0]))
        np.testing.assert_allclose(inputs["joints"][2], self.targets.norm(actions[4]))
        with self.assertRaises(ValueError):
            load_extra(*args, [parent])
        video.write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            load_extra(*args, [])

    def test_acquisition_cutoff_and_equal_task_draws(self):
        from so101.data.demonstrations import Demonstration
        from so101.trainer.acquisition import acquisition_prefix, BalancedAcquisition
        data = np.zeros((100, 6))
        m = dict(config=dict(control_hz=30,setup=dict(scene=dict(physics_hz=240))), task="lift",
                 first_pickup_tick=None, crossing_step=64, phases=["lift"]*100)
        d = Demonstration(self.path, m, data, data, "sha")
        self.assertEqual(len(acquisition_prefix(d).actions), 64)
        m["first_pickup_tick"] = 399
        self.assertEqual(len(acquisition_prefix(d).actions), 50)
        m.update(task="stack", crossing_step=None)
        self.assertEqual(len(acquisition_prefix(d).actions), 50)
        self.assertEqual(len(d.actions), 100)
        class DS:
            episode_offsets = [0,5,13,22]
            def __len__(self):
                return self.episode_offsets[-1]
        sampler = BalancedAcquisition([DS(),DS()], 32, 10, 42)
        for batch in sampler:
            self.assertEqual(sum(i<22 for i in batch), 16)
            self.assertTrue(all(0<=i<44 for i in batch))
        self.assertEqual(list(sampler), list(sampler))

    def test_shared_checkpoint_transfer_preserves_predictions(self):
        import torch
        from so101.trainer.acquisition import initialize
        from so101.policy.actor import ChunkActor
        config = dict(width=32, height=32, history_stride=5, horizon=30, execute=5, hidden=48,
                      heads=6, layers=1, dropout=.1, command_conditioning="none")
        actor = ChunkActor(**config).eval()
        path = self.path/"shared.pt"
        spec = dict(model=config, targets={}, tasks=["lift","stack"], split_seed=42, epochs=5, checksums="digest")
        torch.save(dict(spec=spec, epoch=5, actor=actor.state_dict()), path)
        rgb = torch.zeros(1,2,2,3,32,32, dtype=torch.uint8)
        q = torch.rand(1,3,6)
        for condition in ("none","full"):
            model = dict(config,command_conditioning=condition)
            task = ChunkActor(**model).eval()
            initialize(task,path,model,{},"digest")
            torch.testing.assert_close(actor(rgb,q),task(rgb,q))
            with self.assertRaises(ValueError):
                initialize(task,path,model,{},"wrong")

    def test_segment_launcher_stages_and_seeds(self):
        from scripts import run_mixed_bc as study
        args = SimpleNamespace(study=self.path,data=Path("data"),archive=Path("archive"),
                               demo_study=False,segment_study=True,dry_run=True)
        with patch.object(study,"run") as run, patch.object(study,"evaluate") as evaluate:
            study.study(args,["lift","stack"])
        self.assertEqual([c.args[2] for c in run.call_args_list],
                         ["lift","stack","prepare","training","training","pretrain","training","training"])
        commands = [c.args[3] for c in run.call_args_list if c.args[2]=="training"]
        self.assertEqual([(c[c.index("--demo-variant")+1],c[c.index("--task")+1],
                           "--segments" in c,"--acquisition" in c) for c in commands],
                         [("D5","stack",False,False),("D6","stack",True,False),
                          ("D7","stack",True,True),("D7","lift",False,True)])
        self.assertEqual(evaluate.call_count,4)
        for call in evaluate.call_args_list:
            self.assertEqual(call.args[3:],("development","--seed-start",610000,"--episodes",100))

    def test_paired_dwell_metric_and_remaining_time(self):
        from scripts.compare_bc import compare
        from scripts.run_mixed_bc import remaining_after_d5
        paths = []
        for i in range(2):
            trial = dict(seed=1, pickup_by_300=True, reason="timeout", relaxed_stack=bool(i))
            report = dict(task="stack", environment={}, seed_exclusions=dict(verified=True), episodes=[trial],
                          total=1, success_rate=0., wilson_95=[0.,.79], pickup_rate_by_300=1.,
                          grasp_rate=1., contact_rate=1., relaxed_stack_rate=float(i))
            path = self.path / f"report{i}.json"
            path.write_text(json.dumps(report))
            paths.append(path)
        row = compare(paths)["runs"][1]
        self.assertEqual(row["relaxed_stack_paired"]["gains"], 1)
        self.assertEqual(row["success_paired"]["gains"], 0)
        for stage in ("training", "development"):
            (self.path / f"{stage}.job.json").write_text(json.dumps(dict(elapsed_seconds=3600)))
        with patch("builtins.print") as out:
            remaining_after_d5(self.path)
            self.assertIn("5.9 more hours", out.call_args.args[0])
            (self.path / "training.job.json").write_text(json.dumps(dict(elapsed_seconds=600, resumed=True)))
            remaining_after_d5(self.path)
            self.assertEqual(out.call_count, 1)
