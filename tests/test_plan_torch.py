"""Exercise production plan_step without importing CUDA model kernels."""
import ast
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from craftax_rl.credit import turn_advantages
try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'requires torch')
class PlanTests(unittest.TestCase):
    def test_turn_plan_keeps_equal_total_returns_and_rejects_mixed_versions(self):
        source = Path(__file__).resolve().parents[1] / 'craftax_rl/train.py'
        functions = [n for n in ast.parse(source.read_text()).body
                     if isinstance(n, ast.FunctionDef) and n.name in ('load_meta', 'plan_step')]
        scope = dict(Path=Path, json=json, os=os, torch=torch, turn_advantages=turn_advantages)
        exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), scope)
        with TemporaryDirectory() as tmp:
            run = Path(tmp); (run / 'groups/ready').mkdir(parents=True)
            for gid, versions in enumerate(([4, 4], [3, 4], [3, 3])):
                dirs = []
                for i, rewards in enumerate(([1, 0], [0, 1])):
                    d = run / f'g{gid}-r{i}'; d.mkdir(); dirs.append(str(d))
                    (d / 'meta.json').write_text(json.dumps({'steps': 2}))
                    (d / 'steps.jsonl').write_text('\n'.join(json.dumps({'reward': r, 'penalty': 0}) for r in rewards))
                    torch.save({'versions': torch.tensor(versions)}, d / 'rollout.pt')
                (run / f'groups/ready/g{gid}.json').write_text(json.dumps(dict(
                    group=gid, dirs=dirs, version_start=4, returns=[1, 1])))
            args = SimpleNamespace(groups_per_step=3, credit='turn', gamma=1., max_staleness=0)
            work, info = scope['plan_step'](args, SimpleNamespace(version=4), run)
            self.assertEqual([w['adv'] for w in work], [[0., -1.], [0., 1.]])
            self.assertEqual(info['eligible_episodes'], 2)
            self.assertEqual(info['kept_groups'], 1)
            self.assertEqual(info['dropped_stale'], 2)
            self.assertTrue((run / 'groups/done/g0.json').exists())
            self.assertTrue((run / 'groups/stale/g1.json').exists())
