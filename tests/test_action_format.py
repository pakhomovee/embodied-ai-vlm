import ast
import queue
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
import unittest
from craftax_rl.action_format import parse_action, ACTIONS


class FormatTests(unittest.TestCase):
    def test_only_complete_legal_action_objects(self):
        for action in ACTIONS:
            self.assertEqual(parse_action('{"action":"'+action+'"}'), action)
        for text in ['{"action":"MOVE"}', '{"action":"LEFT"', '', 'LEFT']:
            self.assertIsNone(parse_action(text))
        self.assertEqual(parse_action('```json\n{"action":"LEFT"}\n```'), 'LEFT')

    def test_engine_stops_valid_reply_without_sampling_its_inserted_closing_tokens(self):
        path = Path(__file__).resolve().parents[1] / 'craftax_rl/engine.py'
        tree = ast.parse(path.read_text())
        nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name in ('Detok','Turn')]
        engine=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Engine')
        nodes.append(next(n for n in engine.body if isinstance(n,ast.FunctionDef) and n.name=='_on_sample'))
        ns=dict(queue=queue,dataclass=dataclass,field=field,parse_action=parse_action)
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),ns)
        for enabled, valid in [(True,True),(True,False),(False,True)]:
            text='{"action":"LEFT"}' if valid else '{"action":"MOVE"}'
            tok=SimpleNamespace(decode=lambda ids,**kw: text if ids else '')
            turn=ns['Turn'](events=queue.Queue(),max_think=10,max_reply=96,temperature=1.,prompt_tokens=3,
                            phase='reply',stop_on_action=enabled,think=ns['Detok'](tok),reply=ns['Detok'](tok))
            session=SimpleNamespace(turn=turn,logp=[],topk_ids=[],topk_logp=[],versions=[])
            engine=SimpleNamespace(tok=tok,version=7,chat=SimpleNamespace(im_end=2,newline=[3]),_flush=lambda t: None)
            ns['_on_sample'](engine,session,1,-.5,[1],[-.5])
            self.assertEqual(turn.closing, enabled and valid)
            self.assertEqual(session.versions,[7])
            self.assertEqual(session.logp,[-.5])
            self.assertEqual(turn.feed,[(1,True),(2,False),(3,False)] if enabled and valid else [(1,True)])
