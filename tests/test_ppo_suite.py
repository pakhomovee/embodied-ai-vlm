"""Test orchestration without launching training or touching final maps."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from ppo_baseline import suite


class SuiteTests(unittest.TestCase):
    def test_assisted_only_clones_pickaxe_tasks(self):
        with tempfile.TemporaryDirectory() as folder, patch('subprocess.run') as run:
            with patch('sys.argv', ['suite', '--out', folder, '--assisted']):
                suite.main()
            self.assertEqual(run.call_count, 4)
            for task, call in zip(suite.TASKS, run.call_args_list):
                command = call.args[0]
                self.assertIn(task, command)
                self.assertIn('--reward', command)
                self.assertEqual('--bc-epochs' in command, task.endswith('pickaxe'))
                self.assertNotIn('--evaluate', command)

    def test_resume_only_existing_snapshots(self):
        with tempfile.TemporaryDirectory() as folder, patch('subprocess.run') as run:
            checkpoint = Path(folder) / 'wood_pickaxe' / 'latest.msgpack'
            checkpoint.parent.mkdir()
            checkpoint.touch()
            with patch('sys.argv', ['suite', '--out', folder, '--resume']):
                suite.main()
            self.assertIn('--resume', run.call_args_list[0].args[0])
            self.assertTrue(all('--resume' not in c.args[0] for c in run.call_args_list[1:]))

    def test_final_summary_has_separate_denominators(self):
        with tempfile.TemporaryDirectory() as folder, patch('subprocess.run') as run:
            for task in suite.TASKS:
                path = Path(folder) / task
                path.mkdir()
                (path / 'eval-final-best.json').write_text(json.dumps(dict(
                    success_rate=.5, wilson_95=[.1, .9], horizon=32, update=100,
                    episodes=[{'success': True}, {'success': False}])))
            with patch('sys.argv', ['suite', '--out', folder, '--evaluate', 'final']):
                suite.main()
            result = json.loads((Path(folder) / 'summary-final.json').read_text())
            self.assertEqual(len(result), 4)
            self.assertTrue(all(r['successes'] == 1 and r['episodes'] == 2 for r in result.values()))
            self.assertTrue(all('--evaluate' in c.args[0] for c in run.call_args_list))


if __name__ == '__main__':
    unittest.main()
