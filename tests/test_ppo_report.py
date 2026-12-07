import json
from pathlib import Path
import tempfile
import unittest
from ppo_baseline.report import collect


class ReportTests(unittest.TestCase):
    def test_missing_tasks_remain_pending(self):
        with tempfile.TemporaryDirectory() as directory:
            rows = collect(Path(directory), 'final')
            self.assertEqual(len(rows), 4)
            self.assertTrue(all(r['status'] == 'pending' and r['success_rate'] is None for r in rows))

    def test_counts_and_incomplete_cohort(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / 'wood_pickaxe'
            path.mkdir()
            (path / 'config.json').write_text(json.dumps(dict(horizon=32, envs=8, rollout=64)))
            result = dict(task='wood_pickaxe', split='final', horizon=32, update=10,
                          success_rate=.5, wilson_95=[.35, .65],
                          episodes=[dict(seed=s, success=s % 2 == 0) for s in range(4000, 4040)])
            file = path / 'eval-final-best.json'
            file.write_text(json.dumps(result))
            row = collect(root, 'final')[0]
            self.assertEqual(row['successes'], 20)
            self.assertEqual(row['selected_steps'], 5120)
            result['episodes'].pop()
            file.write_text(json.dumps(result))
            with self.assertRaises(ValueError):
                collect(root, 'final')
