"""Replayed attempts are training supervision only. Keep the validation protocol fixed."""
from importlib.util import find_spec
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


@unittest.skipUnless(find_spec("torchrl"), "install the training extra")
class DemoStudyTest(unittest.TestCase):
    def setUp(self):
        import torch
        from so101.actuator.targets import JointTargets
        from so101.config import compose_run
        torch.set_num_threads(2)
        self.targets = JointTargets(**compose_run("training").targets)
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def demo(self, retry, task="lift", off=False, scene=None):
        from so101.data.demonstrations import Demonstration
        n = 145
        first = 25 if retry else 72
        phases = ["approach"] * n
        phases[first-15:first+1] = ["closure"] * 16
        phases[first+1:] = ["lift"] * (n-first-1)
        if task == "stack":
            phases[96:120] = ["carry"] * 24
            phases[120:] = ["release"] * 25
        meta = dict(task=task, phases=phases, config=dict(control_hz=30, setup=dict(scene=dict(physics_hz=240))),
                    criterion="height" if task == "lift" else "stack", crossing_step=96, first_pickup_tick=95*8+1)
        path = self.root / f"{task}-{retry}-{off}.gz"
        with gzip.open(path, "wt") as f:
            for t in range(n):
                supported = (off and 104 <= t < 110) or t >= 138
                grip = (retry and 25 <= t < 33) or 72 <= t < 103
                row = dict(frame=t, step=t+1, grasped=grip, contact_jaws=["a","b"] if grip else [],
                           red_supported_by_green=supported, released=supported, green_supported_by_table=True,
                           center_offset_m=.004 if t >= 138 else .009)
                if scene:
                    scene(t, row)
                if task == "stack" and "object_centers_m" not in row:
                    row["object_centers_m"] = dict(red=[row["center_offset_m"], 0, .045], green=[0, 0, .015])
                print(json.dumps(row), file=f)
        states = np.zeros((n, 6), dtype=np.float32)
        states[:, 0] = np.arange(n) / 3.
        return Demonstration(path, meta, states, states + 1, "digest", diagnostics=path)

    def test_off_center_success_is_a_valid_final_placement(self):
        from so101.data.attempts import analyze
        from so101.data.supervision import diagnostics
        demo = self.demo(False, "stack")
        rows = list(diagnostics(demo))
        for t in range(130, len(rows)):
            rows[t].update(center_offset_m=.009, red_supported_by_green=True, released=True,
                           stable_ticks=(t - 129) * 8, required_ticks=120)
        with gzip.open(demo.diagnostics, "wt") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)
        labels = analyze(demo)
        self.assertEqual(labels.summary["final_placement"], 130)
        self.assertTrue(labels.clean)

    def test_first_grasp_is_not_the_successful_closure(self):
        from so101.data.attempts import analyze, audit, schedule
        from so101.data.demonstrations import sampling_weights
        for task in ("lift", "stack"):
            d = self.demo(True, task)
            old = d.metadata["phases"].copy()
            labels = analyze(d)
            self.assertTrue(labels.summary["earlier_grasp_gap10"])
            self.assertEqual(labels.summary["successful_grasp_start"], 72)
            self.assertEqual(labels.summary["event_frame"], 95)
            self.assertEqual(labels.phases[25], "approach")
            self.assertEqual(labels.phases[57:73].tolist(), ["closure"]*16)
            self.assertEqual(d.metadata["phases"], old)
            result = audit(d, labels)
            self.assertAlmostEqual(result["weight_closure_without_success"], result["first_closure_weight"])
            self.assertEqual(schedule([labels], "D0"), (None, None))
            starts, weights = schedule([labels], "D1")
            self.assertIsNone(weights)
            self.assertLess(starts[25], starts[72])
            self.assertGreater(sampling_weights(d, 0, False)[25], sampling_weights(d, 0, False)[72])
            if task == "stack":
                self.assertEqual(labels.phases[110], "carry")
                self.assertEqual(labels.phases[123], "release")
            else:
                self.assertNotIn("hold", labels.phases)

    def test_near_miss_without_grasp_and_short_contact_flicker(self):
        from so101.data.attempts import analyze, losses, reopenings
        d = self.demo(False)
        d.actions[:, -1] = 45
        d.actions[63:66, -1] = 18
        self.assertTrue(analyze(d).summary["near_contact_reopen15"])
        self.assertFalse(reopenings(d.actions[:, -1], np.zeros(145, bool), 72))
        self.assertFalse(losses(np.array([True]*5+[False]*9+[True]*10), 14))

    @staticmethod
    def slide(t, row, released=False):
        if 103 <= t < 138:
            waiting = released and 105 <= t < 119
            row.update(red_supported_by_green=True, released=waiting, grasped=not released,
                       contact_jaws=[] if waiting else (["a"] if released else ["a", "b"]),
                       center_offset_m=.009 - .001 * min(5, max(0, t-119)))

    def test_slide_and_post_release_nudge_are_supervised_during_the_miss(self):
        from so101.data.attempts import analyze, schedule
        from so101.data.demonstrations import DemonstrationDataset
        from so101.evaluation.offline import windows
        for released in (False, True):
            d = self.demo(False, "stack", scene=lambda t, r: self.slide(t, r, released))
            a = analyze(d)
            self.assertFalse(a.clean)
            self.assertTrue(a.summary["off_center_support"])
            self.assertEqual(a.summary["off_center_release"], released)
            self.assertEqual(a.roles[103], "failed")
            self.assertEqual(a.roles[110], "failed" if released else "correction")
            self.assertEqual(a.roles[120], "realign")
            self.assertEqual(a.phases[120], "release")
            self.assertTrue(a.recovery[120])
            self.assertFalse(a.recovery[110])
            self.assertEqual(a.roles[95], "normal")  # never move a failure back through pickup
            for v in ("D1", "D2", "D3", "D4"):
                starts, weights = schedule([a], v)
                if v == "D1":
                    self.assertIsNone(weights)
                    self.assertTrue((starts > 0).all())
                elif v == "D2":
                    np.testing.assert_allclose(weights[0][[103, 120]], [.2, 1.5])
                elif v == "D3":
                    self.assertFalse(starts.any())
                else:
                    self.assertGreater(starts[120], 0)
                    self.assertEqual(starts[110], 0)
            ds = DemonstrationDataset([d], self.targets, (16, 16), horizon=30)
            starts, groups = windows(ds, 5, [a])
            self.assertIn(starts.index(120), groups["attempt/realignment"])

    def test_no_realignment_credit_for_settling_moving_only_green_or_undone_progress(self):
        from so101.data.attempts import analyze
        for case in ("settling", "green", "undone"):
            def scene(t, row):
                self.slide(t, row)
                if case == "settling" and t >= 103:
                    row.update(released=True, grasped=False, contact_jaws=[])
                if case == "green":
                    row["object_centers_m"] = dict(red=[.009, 0, .045], green=[.009-row["center_offset_m"], 0, .015])
                if case == "undone" and t >= 130:
                    row.update(released=True, grasped=False, contact_jaws=[], center_offset_m=.009 if t < 138 else .004)
            labels = analyze(self.demo(False, "stack", scene=scene))
            self.assertFalse(labels.clean)
            self.assertEqual(labels.summary["realignment_spans"], [], case)

    def test_off_center_requires_sustained_support_after_pickup(self):
        from so101.data.attempts import analyze
        from so101.evaluation.placement import misplacements, placement_summary
        def scene(t, row):
            if t <= 95 or 102 <= t < 104 or 108 <= t < 125:
                row.update(red_supported_by_green=True, green_supported_by_table=t < 108 or t >= 120,
                           center_offset_m=.005 if t >= 120 else .008)
        self.assertTrue(analyze(self.demo(False, "stack", scene=scene)).clean)
        self.assertEqual(misplacements([]), ([], []))
        self.assertEqual(misplacements([(True, False)] + [(True, True)]*2), ([(0, 3)], []))
        episodes = [dict(off_center_support=False, off_center_release=False, reason="success")]
        self.assertIsNone(placement_summary(episodes)["success_given_off_center"])
        episodes += [dict(off_center_support=True, off_center_release=True, reason="timeout"),
                     dict(off_center_support=True, off_center_release=False, reason="success")]
        self.assertEqual(placement_summary(episodes),
                         dict(off_center_episodes=2, off_center_releases=1,
                              successes_after_off_center=1, success_given_off_center=.5))

    def test_d2_gradients_cross_boundary_and_d4_stops_at_first_gap(self):
        import torch
        from so101.data.attempts import analyze, schedule
        from so101.data.demonstrations import DemonstrationDataset
        from so101.trainer.bc import chunk_loss
        d = self.demo(True, "stack", off=True)
        a = analyze(d)
        self.assertEqual(a.summary["final_placement"], 138)
        self.assertTrue(a.summary["off_center_release"])
        self.assertTrue(a.recovery[33])
        self.assertFalse(a.recovery[104])
        self.assertTrue(a.recovery[110])
        for variant in ["D2", "D4"]:
            starts, weights = schedule([a], variant)
            ds = DemonstrationDataset([d], self.targets, (16,16), history_stride=5,
                                      horizon=30, target_weights=weights)
            ds.video_frames = lambda _: np.zeros((145,2,3,16,16), np.uint8)
            if variant == "D2":
                _, _, mask, w = ds[9]
                np.testing.assert_allclose(w[[0,1,24]], [1., .2, .5])
                np.testing.assert_allclose(weights[0][[72,76,138]], [1.5, 1., 1.5])
                self.assertTrue(mask.all())
                guesses = torch.ones(1,30,6, requires_grad=True)
                chunk_loss(guesses, torch.zeros_like(guesses), torch.tensor(w)[None]).backward()
                grad = guesses.grad[0,:,0]
                self.assertAlmostEqual(float(grad[1]/grad[0]), .2)
            else:
                self.assertEqual(starts[25], 0.)
                with self.assertRaises(ValueError):
                    ds[25]
                inputs, _, _, _ = ds[33]
                np.testing.assert_allclose(inputs["joints"][0], self.targets.norm(d.states[28]))
                np.testing.assert_allclose(inputs["joints"][-1], self.targets.norm(d.actions[32]))
                _, y, mask, w = ds[85]
                # The next recovery begins within 30 steps. It cannot leak into this chunk.
                self.assertTrue(mask.any())
                self.assertFalse(mask[25:].any())
                self.assertFalse(y[~mask].any())
                np.testing.assert_array_equal(w, mask)
                self.assertEqual(ds[144][3].sum(), 1.)

    def test_matched_schedule_and_resume_across_curriculum_boundary(self):
        from so101.data.attempts import analyze, schedule, AttemptBatches, VARIANTS
        from so101.data.demonstrations import DemonstrationDataset, VideoBatches
        demos = [self.demo(False), self.demo(True, "stack", True)] * 3
        labels = list(map(analyze, demos))
        ds = DemonstrationDataset(demos, self.targets, (16,16), horizon=30, phase_balance=True)
        def sampler(which):
            starts, _ = schedule(labels, which)
            return AttemptBatches(VideoBatches(ds, 32, 42), labels, which, starts, 20, 42)
        base = VideoBatches(ds, 32, 42)
        first = list(base)
        second = list(base)
        d3 = sampler("D3")
        d3.epoch = 10
        expected = list(d3)
        for which in VARIANTS:
            s = sampler(which)
            s.epoch = 10
            batches = list(s)
            self.assertEqual(list(map(len, first)), list(map(len, batches)))
            if which == "D0":
                self.assertEqual(first, batches)
            if which in ("D3", "D4"):
                self.assertEqual(batches, expected)
                self.assertTrue(all(labels[ds.index[j][0]].clean for batch in batches for j in batch))
            resumed = sampler(which)
            resumed.generator.set_state(s.generator.get_state())
            resumed.epoch = s.epoch = 11
            batches = list(s)
            self.assertEqual(batches, list(resumed))
            self.assertEqual(list(map(len, second)), list(map(len, batches)))
            self.assertEqual(s.samples["sim_starts"], len(ds))
            if which == "D4":
                recovery = [ds.index[j] for batch in batches for j in batch if not labels[ds.index[j][0]].clean]
                self.assertEqual(len(recovery), len(ds)//4)
                self.assertTrue(all(labels[i].recovery[t] for i,t in recovery))

    def test_diagnostics_add_groups_without_changing_validation_windows(self):
        from so101.data.attempts import analyze
        from so101.data.demonstrations import DemonstrationDataset
        from so101.evaluation.offline import windows
        demos = [self.demo(False), self.demo(True, "stack", off=True)]
        ds = DemonstrationDataset(demos, self.targets, (16, 16), horizon=30)
        starts, groups = windows(ds, 5)
        measured, enriched = windows(ds, 5, list(map(analyze, demos)))
        self.assertEqual(starts, measured)
        self.assertEqual(groups, {key: enriched[key] for key in groups})
        self.assertCountEqual(enriched["all"], enriched["attempt/clean"] + enriched["attempt/retry"])
        self.assertTrue(enriched["attempt/successful_closure"])
        self.assertTrue(enriched["attempt/recovery"])
        self.assertFalse(set(enriched["attempt/failed"]) & set(enriched["attempt/recovery"]))

    @unittest.skipUnless(find_spec("duckdb"), "install the lerobot-data extra")
    def test_frozen_release_matches_committed_attempts(self):
        from scripts.audit_bc_attempts import audit_task
        base = Path(__file__).resolve().parents[1]
        data = base / "dataset/lerobot-v3-bc-v1"
        if not all((data / "sim" / task / "provenance.json").is_file() for task in ("lift", "stack")):
            self.skipTest("both simulation collections are needed")
        with (base / "experiments/records/grasp-attempts.csv").open() as f:
            expected = list(csv.DictReader(f))
        actual = []
        for task, count, clean in [("lift", 31, 15), ("stack", 40, 11)]:
            rows = list(audit_task(data, task))
            train = [r for r in rows if r["split"] == "train"]
            self.assertEqual(len(train), count)
            self.assertEqual(sum(r["clean"] for r in train), clean)
            self.assertEqual(sum(r["earlier_grasp_gap10"] for r in train), 10)
            if task == "stack":
                self.assertEqual(sum(r["off_center_support"] for r in train), 19)
                self.assertEqual(sum(r["off_center_release"] for r in train), 10)
                for row in rows:
                    for a, b in row["realignment_spans"]:
                        self.assertTrue(any(i <= a and j >= b for i, j in row["recovery_spans"]))
                        self.assertFalse(any(i < b and j > a for i, j in row["off_center_release_spans"]))
            actual.extend({k: str(v) if v is not None else "" for k,v in r.items()} for r in rows)
        self.assertEqual(actual, expected)

    def test_launcher_order_and_seed_blocks(self):
        from scripts import run_mixed_bc as study
        args = SimpleNamespace(study=self.root, data=Path("data"), demo_study=True, dry_run=True)
        with patch.object(study, "run") as run, patch.object(study, "evaluate") as evaluate:
            study.study(args, ["lift", "stack"])
        commands = [c.args[3] for c in run.call_args_list if c.args[2] == "training"]
        self.assertEqual([(c[c.index("--demo-variant")+1], c[c.index("--task")+1]) for c in commands],
                         [(v, t) for v in study.DEMOS for t in ("lift","stack")])
        self.assertTrue(all("--real-data" not in c and "bc.early_stop=false" in c for c in commands))
        self.assertEqual(len({c[c.index("--output")+1] for c in commands}), 10)
        self.assertEqual(evaluate.call_count, 10)
        for call in evaluate.call_args_list:
            self.assertEqual(call.args[3:], ("development","--seed-start",610000,"--episodes",100))
