import unittest
from craftax_rl.eval_memory import compare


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
