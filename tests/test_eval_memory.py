import unittest
import json
import tempfile
from pathlib import Path
from craftax_rl.eval_memory import compare, score_episode


class MemoryEvaluationTests(unittest.TestCase):
    def test_pairs_by_seed_and_reports_differences(self):
        a=[dict(seed=s,achievements=1,env_return=0,invalid_fraction=.5,longest_repeated_no_reward=4) for s in (1,2)]
        b=[dict(seed=s,achievements=2,env_return=1,invalid_fraction=0,longest_repeated_no_reward=2) for s in (2,1)]
        result=compare(a,b,100)
        self.assertEqual(result['achievements']['paired_difference'],1)
        self.assertEqual(result['achievements']['bootstrap_95'],[1,1])
        self.assertEqual(result['invalid_fraction']['paired_difference'],-.5)

    def test_different_seeds_rejected(self):
        with self.assertRaises(ValueError): compare([dict(seed=1)],[dict(seed=2)])

    def test_scores_actual_crafting_and_survival(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/'meta.json').write_text(json.dumps(dict(seed=7, achievements=['COLLECT_WOOD','MAKE_WOOD_PICKAXE'],
                episode_return=2., end_reason='training_complete')))
            rows=[dict(action='DO',result='no visible effect',reward=0,new_achievements=[],valid=True),
                  dict(action='DO',result='no visible effect',reward=0,new_achievements=[],valid=False)]
            (p/'steps.jsonl').write_text('\n'.join(json.dumps(r) for r in rows))
            r=score_episode(p)
            self.assertEqual(r['wood_pickaxe'],1)
            self.assertEqual(r['stone_pickaxe'],0)
            self.assertEqual(r['survived_budget'],1)
            self.assertEqual(r['longest_repeated_no_reward'],2)
            self.assertEqual(r['invalid_fraction'],.5)
