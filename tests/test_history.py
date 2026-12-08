import json
import unittest
from craftax_rl.history import TurnHistory


def row(step, thinking='plan to collect wood'):
    return dict(step=step, thinking=thinking, answer='{"action":"DO"}', action='DO',
                valid=True, result='collected wood', reward=1., new_achievements=['COLLECT_WOOD'])


class HistoryTests(unittest.TestCase):
    def test_order_window_and_reset(self):
        h=TurnHistory(2)
        for i in range(3): h.append(**row(i))
        text,count=h.context('current feedback')
        payload=json.loads(text.split('<recent_turns>\n')[1].split('\n</recent_turns>')[0])
        self.assertEqual([r['step'] for r in payload],[1,2])
        self.assertEqual(payload[0]['thinking'],'plan to collect wood')
        self.assertEqual(count,2)
        h.clear();self.assertEqual(h.context('new game'),('new game',0))

    def test_character_budget_keeps_latest_outcome(self):
        h=TurnHistory(8,512);h.append(**row(0,'x'*2000));h.append(**row(1,'y'*2000))
        text,count=h.context('now')
        payload=text.split('<recent_turns>\n')[1].split('\n</recent_turns>')[0]
        self.assertLessEqual(len(payload),512)
        self.assertEqual(json.loads(payload)[0]['step'],1)
        self.assertIn('collected wood',payload)
        self.assertEqual(count,1)

    def test_disabled(self):
        h=TurnHistory(0);h.append(**row(0));self.assertEqual(h.context('now'),('now',0))
