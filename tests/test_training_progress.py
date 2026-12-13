import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from so101.visualization.progress import load_progress, render, write_snapshot


class TrainingProgressTest(unittest.TestCase):
    def test_reads_zero_validations_and_ignores_pending_jsonl_tail(self):
        with TemporaryDirectory() as scratch:
            run = Path(scratch) / "lift-ppo"
            run.mkdir()
            env = {"hold_s": 3.0, "max_steps": 390}
            (run / "run.json").write_text(json.dumps({"task": "lift", "environment": env}))
            (run / "metrics.jsonl").write_text('{"update": 4, "transitions": 128}\n'
                                             'not json\n'
                                             '{"update": 5, "reward": 0.1}\n'
                                             '{"update": 6, "reward":')
            report = {"total": 1, "successes": 0, "wilson_95": [0.0, 0.793],
                      "episodes": [{"seed": 500_000, "reason": "timeout", "longest_hold_s": 0.0}]}
            (run / "validation-005.json").write_text(json.dumps(report))
            (run / "test.json").write_text(json.dumps(report))

            payload = load_progress([run])
            self.assertEqual(len(payload["warnings"]), 1)
            self.assertIn("line 2", payload["warnings"][0])
            data, = payload["runs"]
            self.assertEqual(data["stage"], "ppo")
            self.assertEqual([row["step"] for row in data["metrics"]], [4, 5])
            validation, = data["validation"]
            self.assertEqual((validation["step"], validation["rate"]), (5, 0.0))
            self.assertEqual(validation["thresholds"]["hold_s"], 3.0)
            self.assertEqual(validation["episodes"][0]["seed"], "500000")
            self.assertIsNotNone(validation["protocol"])
            self.assertIsNone(data["test"]["protocol"])
            self.assertIsNone(data["test"]["thresholds"]["hold_s"])

    def test_report_protocol_uses_evaluation_override_and_snapshot_escapes_payload(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            run = root / "stack & example"
            run.mkdir()
            (run / "run.json").write_text(json.dumps(
                {"task": "stack", "stage": "bc", "environment": {"dwell_s": .5}}))
            row = {"seed": 42, "reason": "success", "center_offset_m": .0035, "stable_s": 1.0}
            result = {"total": 1, "successes": 1, "wilson_95": [.2, 1], "episodes": [row]}
            (run / "validation-002.json").write_text(json.dumps(result))
            (run / "test.json").write_text(json.dumps(
                {**result, "environment": {"dwell_s": 1.0}, "checkpoint": "</script>"}))
            payload = load_progress([run])
            entry, = payload["runs"]
            self.assertNotEqual(entry["test"]["protocol"], entry["validation"][0]["protocol"])
            self.assertEqual(entry["test"]["thresholds"]["dwell_s"], 1.0)
            html = render(payload)
            self.assertIn("data-mode=\"snapshot\"", html)
            self.assertIn('"checkpoint": "\\u003c/script>"', html)
            path = root / "export" / "progress.html"
            write_snapshot(path, html)
            self.assertEqual(path.read_text(), html)

    def test_best_checkpoint_uses_pickup_then_nll_and_persisted_epoch(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "run.json").write_text(json.dumps({
                "stage": "bc", "task": "stack", "training": {"bc": {"pickup_only": True}}}))
            (run / "metrics.jsonl").write_text("".join(
                json.dumps({"epoch": i, "validation_nll": loss}) + "\n"
                for i, loss in enumerate([3., 1., 2.], 1)))
            for epoch, rate in enumerate([.75, .25, .75], 1):
                (run / f"validation-{epoch}.json").write_text(json.dumps(
                    {"successes": 0, "total": 4, "pickup_rate_by_300": rate}))
            self.assertEqual(load_progress([run])["runs"][0]["best"],
                             {"step": 3, "metric": "pickup_rate_by_300", "value": .75})
            (run / "run.json").write_text(json.dumps({"stage": "bc", "task": "stack"}))
            self.assertEqual(load_progress([run])["runs"][0]["best"]["step"], 2)
            (run / "best.json").write_text(json.dumps({"epoch": 1, "metric": "success_rate", "value": 0}))
            self.assertEqual(load_progress([run])["runs"][0]["best"]["step"], 1)

    def test_legacy_offline_selection_and_filtered_demo_counts(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            (run / "run.json").write_text(json.dumps({
                "stage": "bc", "task": "lift", "training": {"bc": {"evaluation_episodes": 0}}}))
            (run / "metrics.jsonl").write_text("".join(
                json.dumps({"epoch": i, "validation_nll": loss}) + "\n"
                for i, loss in enumerate([2., -1., -1.], 1)))
            (run / "dataset.json").write_text(json.dumps({"episodes": [
                {"split": "train", "used_steps": 0}, {"split": "train", "used_steps": 17},
                {"split": "validation", "pickup_prefix_steps": 0}, {"split": "validation"}]}))
            entry, = load_progress([run])["runs"]
            self.assertEqual(entry["dataset"], {"train": 1, "validation": 1})
            self.assertEqual(entry["best"], {"step": 2, "metric": "validation_nll", "value": -1.})
