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
