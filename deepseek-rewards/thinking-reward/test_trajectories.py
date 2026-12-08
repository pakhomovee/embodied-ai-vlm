"""Generated spatial, HUD, and replay tests. No network or API key needed."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from extract import HERE, PROMPT, read
from hud import ITEMS, VITALS, verify_hud
from score import DIRECTIONS, ObservationHistory, build, payout, verify

# Independent fixture vocabulary. Adding a terrain entry only to this matrix must fail.
BLOCKS = ('grass water stone tree wood path coal iron diamond crafting_table furnace '
          'sand lava plant ripe_plant').split()
NAMES = {b: b.replace('_', ' ') for b in BLOCKS}
NAMES.update(wood='wood block', coal='coal ore', iron='iron ore', diamond='diamond ore', crafting_table='workbench',
             unripe_plant='unripe plant')


def scene(background='sand'):
    return dict(grid=[[background] * 9 for _ in range(7)], mobs={}, facing='up', x=0, y=0)


def claim(obj, quote, scope='view', positive=True):
    return dict(object=obj, quote=quote, scope=scope, positive=positive, status='retained')


def judge(state, obj, quote, scope='view', positive=True):
    return verify(claim(obj, quote, scope, positive), True, quote, state)[0]


class SpatialMatrix(unittest.TestCase):
    def test_every_block_in_view_and_quadrants(self):
        for block in BLOCKS:
            name = NAMES[block]
            for dx, horizontal in [(-1, 'left'), (1, 'right')]:
                for dy, vertical in [(-1, 'top'), (1, 'bottom')]:
                    with self.subTest(block=block, dx=dx, dy=dy):
                        self.assertIn(block, PROMPT)
                        s = scene('grass' if block == 'sand' else 'sand')
                        quote = f'I see {name}.'
                        absent = f'I see no {name}.'
                        quadrant = f'There is a {name} tile in the {vertical}-{horizontal}.'
                        self.assertEqual(judge(s, block, quote), 'contradicted')
                        self.assertEqual(judge(s, block, absent, positive=False), 'supported')
                        s['grid'][3-dy][4+dx] = block
                        self.assertEqual(judge(s, block, quadrant, 'qualified'), 'contradicted')
                        s['grid'][3+dy][4+dx] = block
                        self.assertEqual(judge(s, block, quote), 'supported')
                        self.assertEqual(judge(s, block, absent, positive=False), 'contradicted')
                        self.assertEqual(judge(s, block, quadrant, 'qualified'), 'supported')
                        s['mobs']['cow'] = [(dx, dy)]
                        self.assertEqual(judge(s, block, quadrant, 'qualified'), 'abstain')

    def test_every_block_and_entity_in_each_facing_direction(self):
        for block in BLOCKS:
            for facing, (dx, dy) in DIRECTIONS.items():
                with self.subTest(block=block, facing=facing):
                    s = scene('grass' if block == 'sand' else 'sand')
                    s['facing'] = facing
                    q = f'I am facing the {NAMES[block]}.'
                    self.assertEqual(judge(s, block, q, 'faced'), 'contradicted')
                    s['grid'][3+dy][4+dx] = block
                    self.assertEqual(judge(s, block, q, 'faced'), 'supported')
                    for mob in ['zombie', 'skeleton', 'cow']:
                        s['mobs'] = {mob: [(dx, dy)]}
                        self.assertEqual(judge(s, block, q, 'faced'), 'abstain')
                        self.assertEqual(judge(s, mob, f'I am facing the {mob}.', 'faced'), 'supported')

    def test_maturity_and_reference(self):
        s = scene()
        s['grid'][2][4] = 'plant'
        for tile, ripe, unripe in [('plant','contradicted','supported'), ('ripe_plant','supported','contradicted')]:
            s['grid'][2][4] = tile
            self.assertEqual(judge(s,'plant','I see a plant.'), 'supported')
            self.assertEqual(judge(s,'ripe_plant','I see a ripe plant.'), ripe)
            self.assertEqual(judge(s,'unripe_plant','I see an unripe plant.'), unripe)
            self.assertEqual(judge(s,'plant','I see a ripe plant.'), 'abstain')
        for q in ['I have iron in inventory.', 'I see an iron sword.', 'Maybe I see iron.']:
            self.assertEqual(judge(s, 'iron', q), 'abstain')
        for obj in ['invalid', 'out_of_bounds', 'gold']:
            self.assertEqual(judge(s,obj,f'I see {obj}.'), 'abstain')


class GeneratedTrajectories(unittest.TestCase):
    def test_gather_and_revisit_through_replay_entry_point(self):
        # Three simulated episodes with the same movement pattern and different deposits.
        def write(path, rows):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(''.join(json.dumps(r)+'\n' for r in rows))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root/'thinking-reward'
            states, labels, hud_labels = [], [], []
            for seed, ore in enumerate(['coal', 'iron', 'diamond']):
                ep = f'qwen-generated/s{seed}-r0'
                rows = []
                for i, (offset, amount, action, result) in enumerate([
                    (2,0,'RIGHT','moved right'), (1,0,'DO',f'collected {ore}'),
                    (None,1,'LEFT','moved left'), (None,1,'RIGHT','moved right'),
                    (None,1,'DO','nothing happened')], 1):
                    s = scene()
                    if offset is not None:
                        s['grid'][3][4+offset] = ore
                    states.append(dict(s,ep=ep,turn=i))
                    q = f'I see {ore}.' if i < 4 else f'I see no {ore}.'
                    h = f'I have {amount} {ore}.'
                    if i == 5:
                        q = f'Maybe I see {ore}.'
                    rows.append(dict(thinking=q+' '+h, inventory={ore:amount}, stats={},
                                     result=result, action=action, reward=1 if i==2 else 0))
                    labels.append(dict(ep=ep, turn=i, claims=[claim(ore,q,positive=i!=4)],accepted=[0]))
                    hud_labels.append(dict(ep=ep,turn=i,claims=[dict(field=ore,quote=h,op='eq',value=amount)],accepted=[0]))
                write(root/'replays'/ep/'steps.jsonl',rows)
            write(root/'grounding-audit/visible-states.jsonl',states)
            write(data/'claims.jsonl',labels)
            write(data/'hud-claims.jsonl',hud_labels)
            with patch('score.HERE',data):
                scored = build(root/'replays')
            for start in range(0,15,5):
                group = scored[start:start+5]
                self.assertEqual([r['thinking'] for r in group],[.05,0,-.05,0,0])
                self.assertEqual([r['combined'] for r in group],[.05,1,-.05,0,0])
                self.assertEqual([r['penalty_only'] for r in group],[0,1,-.1,0,0])

    def test_hud_transitions_for_every_field(self):
        for field in sorted(ITEMS | VITALS):
            section = 'inventory' if field in ITEMS else 'stats'
            history = ObservationHistory()
            prior = None
            for i, amount in enumerate([2,2,1,2],1):
                name = field.replace('_',' ')
                snap = {'inventory':{}, 'stats':{}, section:{field:amount}}
                q = f'My {name} count is {amount}.'
                c = dict(field=field, op='eq', value=amount, quote=q)
                fact = verify_hud(c,True,q,snap,None,i)
                with self.subTest(field=field, i=i):
                    self.assertEqual(fact[0],'supported')
                    self.assertEqual(payout([fact],history.update(scene(),snap,prior),0)[0],5 if i==3 else 0)
                    if i>=3:
                        change = amount - prior[section][field]
                        q = f'My {name} just changed by {change:+d}.'
                        c.update(op='delta',value=change,quote=q)
                        self.assertEqual(verify_hud(c,True,q,snap,prior,i)[0],'supported')
                        self.assertEqual(verify_hud(c,True,q,prior,snap,i)[0],'contradicted')
                prior = snap

    def test_actual_deepseek_extractions_on_synthetic_thoughts(self):
        cases = json.loads((HERE/'synthetic-extractions.json').read_text())
        states = {(s['ep'],s['turn']):dict(s,x=0,y=0) for s in read(HERE.parent/'grounding-audit/visible-states.jsonl')}
        expected = [
            {'coal':'supported','furnace':'contradicted'}, {'iron':'supported'},
            {'diamond':'supported','lava':'contradicted'}, {}, {},
        ]
        for case, wanted in zip(cases,expected,strict=True):
            state = states[case['ep'],case['turn']]
            actual = {}
            for n,c in enumerate(case['claims']):
                verdict = verify(c,n in case['accepted'],case['thought'],state)[0]
                if verdict != 'abstain':
                    actual[c['object']] = verdict
            self.assertEqual(actual,wanted)


class EpisodeNovelty(unittest.TestCase):
    def test_silent_exposure_and_delayed_hud_report(self):
        history = ObservationHistory()
        s = scene()
        s['grid'][1][1] = 'furnace'
        first = {'inventory':{'wood':0},'stats':{'health':9}}
        fresh = history.update(s,first,None)
        self.assertIn(('view','furnace'), fresh)
        self.assertNotIn(('hud','health',9), fresh)
        second = {'inventory':{'wood':1},'stats':{'health':9}}
        fresh = history.update(s,second,first)
        self.assertNotIn(('view','furnace'),fresh)
        self.assertIn(('possession','wood'),fresh)
        self.assertIn(('hud','wood',1),fresh)
        self.assertFalse(history.update(s,second,second))
        third = {'inventory':{'wood':2},'stats':{'health':9}}
        fresh = history.update(s,third,second)
        self.assertIn(('hud','wood',2),fresh)
        self.assertNotIn(('possession','wood'),fresh)

    def test_moving_past_same_world_tile_and_repeated_error(self):
        history = ObservationHistory()
        row = dict(inventory={},stats={})
        for i,x in enumerate([0,2,0,2]):
            s = scene()
            s['x'] = x
            s['grid'][2][4+1-x] = 'diamond'
            region = 'top-right' if x==0 else 'top-left'
            q = f'There is a diamond in the {region}.'
            facts = [verify(claim('diamond',q,'qualified'),True,q,s)]
            wrong = 'I see a furnace.'
            facts += [verify(claim('furnace',wrong),True,wrong,s)] * 3
            fresh = history.update(s,row,None if i==0 else row)
            self.assertEqual(payout(facts,fresh,0)[:2],(5 if i==0 else 0,-10))

    def test_generic_plant_facing_gets_no_second_bonus_when_plant_ripens(self):
        history = ObservationHistory()
        snap = dict(inventory={},stats={})
        s = scene()
        for i,tile in enumerate(['plant','ripe_plant']):
            s['grid'][2][4] = tile
            fresh = history.update(s,snap,snap if i else None)
            for obj,expected_bonus in [('plant',5 if i==0 else 0),(tile if i else 'unripe_plant',5)]:
                q = f'I am facing the {obj.replace("_"," ")}.'
                fact = verify(claim(obj,q,'faced'),True,q,s)
                self.assertEqual(fact[0],'supported')
                self.assertEqual(payout([fact],fresh,0)[0],expected_bonus)
