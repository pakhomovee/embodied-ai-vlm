"""Independent expected claims for cached live DeepSeek probes on a known frame."""
import json
import unittest

from extract import HERE, read
from hud import verify_hud
from probe_extraction import EPISODE, MATRIX
from score import verify


class LiveExtractionCoverage(unittest.TestCase):
    def test_map_and_hud_verdicts(self):
        cases = json.loads((HERE/'coverage-extractions.json').read_text())
        states = read(HERE.parent/'grounding-audit/visible-states.jsonl')
        state = next(dict(r,x=0,y=0) for r in states if r['ep']==EPISODE and r['turn']==1)
        # Seed 0, turn 1 recorded pre-action counters. Only fields used by the probe.
        hud = dict(inventory=dict(iron=0,wood_pickaxe=0,diamond=0), stats=dict(health=9,energy=9,drink=9))
        expected = [
            (['grass','water','stone'], []), (['tree','path'], ['wood']),
            ([], ['coal','iron','diamond']), (['sand'], ['crafting_table','furnace']),
            ([], ['lava','plant']), ([], ['ripe_plant','unripe_plant']),
            ([], ['zombie']), ([], ['cow']), ([], ['skeleton']),
            (['iron','wood_pickaxe'], ['health']), (['energy','drink'], ['diamond']), ([], []),
        ]
        for (detector,thought),case,(supported,contradicted) in zip(MATRIX,cases,expected,strict=True):
            with self.subTest(thought=thought):
                self.assertEqual((case['ep'],case['turn'],case['thought'],case['detector']),
                                 (EPISODE,1,thought,detector))
                actual = []
                for i,c in enumerate(case['claims']):
                    accepted = i in case['accepted']
                    if detector=='map':
                        verdict = verify(c,accepted,thought,state)[0]
                        field = c['object']
                    else:
                        verdict = verify_hud(c,accepted,thought,hud,None,1)[0]
                        field = c['field']
                    if verdict!='abstain':
                        actual.append((field,verdict))
                self.assertCountEqual(actual,[(k,'supported') for k in supported] +
                                             [(k,'contradicted') for k in contradicted])

    def test_inventory_readings_misclassified_as_map_wood(self):
        for quote in ['the wood count shows 1', 'wood is present (1)', 'The wood count is 1']:
            for scope in ['view','qualified']:
                with self.subTest(quote=quote,scope=scope):
                    candidate = dict(object='wood',scope=scope,quote=quote,status='retained',positive=True)
                    self.assertEqual(verify(candidate,True,quote,{})[0],'abstain')

    def test_chunk_recovery_reviews_the_final_correction_in_full_context(self):
        from unittest.mock import patch
        from extract import label, thought_chunks
        first = 'A furnace is visible.'
        last = 'I take that back. That tile is stone.'
        thought = first + '\n\n' + last
        self.assertEqual(thought_chunks(thought,25),[first,last])
        candidate = dict(object='furnace',quote=first,scope='view',positive=True,status='retained')
        job = ('synthetic',0,[dict(action='UP',thinking=thought)],['test-image'])
        responses = [({'claims':[candidate]},{}),({'claims':[]},{}),({'accepted':[]},{})]
        with patch('extract.call',side_effect=responses) as api:
            r = label(job,'test-key',chunk_size=25)
        self.assertEqual(r['claims'],[candidate])
        self.assertEqual(r['accepted'],[])
        full_review = json.loads(api.call_args_list[-1].args[0][1]['content'])
        self.assertEqual(full_review['thought'],thought)
        for invocation in api.call_args_list[:2]:
            self.assertEqual(invocation.args[0][1]['content'][1]['image_url']['url'],'test-image')
