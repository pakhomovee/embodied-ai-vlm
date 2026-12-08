"""Regression cases for the evidence and credit rules used in replay review."""
import unittest
from score import payout, verify


class RewardTest(unittest.TestCase):
    def setUp(self):
        self.state = dict(grid=[['grass'] * 9 for _ in range(7)], facing='up', mobs={}, x=0, y=0)

    def verdict(self, quote, scope='view', obj='stone', positive=True, **extra):
        claim = dict(quote=quote, scope=scope, object=obj, positive=positive, status='retained')
        claim.update(extra)
        return verify(claim, True, quote, self.state)[0]

    def test_inventory_and_corrections(self):
        self.assertEqual(self.verdict("The player's stats show they have 1 wood, but no stone.", positive=False), 'abstain')
        self.assertEqual(self.verdict('I see stone.', status='corrected'), 'abstain')

    def test_qualified_and_obscured(self):
        self.assertEqual(self.verdict('There is stone above me.', 'qualified'), 'contradicted')
        self.state['grid'][1][1] = 'stone'
        self.assertEqual(self.verdict('There is stone above me.', 'qualified'), 'abstain')
        self.assertEqual(self.verdict('There is one stone.'), 'abstain')
        self.assertEqual(self.verdict('I see stone.'), 'supported')
        self.state['mobs']['cow'] = [(-3, -2)]
        self.assertEqual(self.verdict('I see stone.'), 'abstain')

    def test_quadrant(self):
        quote = 'The trees are still in the top-left corner'
        self.state['grid'][2][4] = 'tree'  # same column
        self.state['grid'][3][3] = 'tree'  # same row
        self.assertEqual(self.verdict(quote, 'qualified', 'tree'), 'contradicted')
        self.state['grid'][2][3] = 'tree'
        self.assertEqual(self.verdict(quote, 'qualified', 'tree'), 'abstain')
        simple = 'There is a tree in the top-left'
        self.assertEqual(self.verdict(simple, 'qualified', 'tree'), 'supported')
        self.state['mobs']['cow'] = [(-1, -1)]
        self.assertEqual(self.verdict(simple, 'qualified', 'tree'), 'abstain')
        self.assertEqual(self.verdict(simple + ' of the table', 'qualified', 'tree'), 'abstain')

    def test_facing(self):
        self.assertEqual(self.verdict('I am facing a stone.', 'faced'), 'contradicted')
        self.assertEqual(self.verdict('I am not facing a stone.', 'faced', positive=False), 'supported')
        self.assertEqual(self.verdict('Maybe I am facing a stone.', 'faced'), 'abstain')

    def test_mixed_repeat_and_episode_cap(self):
        seen = set()
        facts = [('supported', '', 'A'), ('contradicted', '', 'B')]
        self.assertEqual(payout(facts * 2, {'A'}, 0)[:2], (5, -10))
        self.assertEqual(payout(facts, seen, 1)[:2], (0, -10))
        self.assertEqual(payout([('supported', '', 'C')], {'C'}, 10)[:2], (0, 0))
        self.assertEqual(payout([], seen, 0)[:2], (0, 0))


class HudRewardTest(unittest.TestCase):
    def check(self, quote, field, op, value, prior=8, current=7, turn=3):
        from hud import VITALS, verify_hud
        section = 'stats' if field in VITALS else 'inventory'
        claim = dict(quote=quote, field=field, op=op, value=value)
        previous = None if prior is None else {section: {field: prior}}
        return verify_hud(claim, True, quote, {section: {field: current}}, previous, turn)[0]

    def test_inventory_and_vitals(self):
        quote = 'I have 1 wood, but no stone.'
        self.assertEqual(self.check(quote, 'wood', 'eq', 1, current=1), 'supported')
        self.assertEqual(self.check(quote, 'stone', 'eq', 0, current=0), 'supported')
        self.assertEqual(self.check('Energy 4', 'energy', 'eq', 4, current=9), 'contradicted')
        self.assertEqual(self.check('Low health', 'health', 'eq', 2), 'abstain')

    def test_transition(self):
        self.assertEqual(self.check('I just lost a heart', 'health', 'delta', -1), 'supported')
        self.assertEqual(self.check('My energy went up', 'energy', 'up', None), 'contradicted')
        self.assertEqual(self.check('I just lost a heart', 'health', 'delta', -1, prior=None), 'abstain')
        self.assertEqual(self.check('Step 1: health dropped by one', 'health', 'delta', -1), 'abstain')
        self.assertEqual(self.check('Earlier I lost a heart', 'health', 'delta', -1), 'abstain')
