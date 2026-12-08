"""Bounded, per-game text memory rebuilt as input under the current weights."""
import json
from collections import deque


class TurnHistory:
    def __init__(self, turns=8, max_chars=16000):
        if turns < 0 or max_chars < 512:
            raise ValueError('history turns must be nonnegative and max_chars at least 512')
        self.rows = deque(maxlen=turns)
        self.max_chars = max_chars

    def append(self, *, step, thinking, answer, action, valid, result, reward, new_achievements):
        self.rows.append(dict(step=step, thinking=thinking, answer=answer, action=action,
                              valid=valid, result=result, reward=reward, new_achievements=new_achievements))

    def clear(self):
        self.rows.clear()

    def context(self, current_feedback):
        rows = list(self.rows)
        if not rows:
            return current_feedback, 0
        encode = lambda r: json.dumps(r, ensure_ascii=False)
        while len(rows) > 1 and len(encode(rows)) > self.max_chars:
            rows.pop(0)
        if len(encode(rows)) > self.max_chars:
            # Keep the last action/outcome even if its thought was unusually long.
            rows = [dict(rows[-1])]
            rows[0]['thinking'] = '[reasoning omitted: history character budget exceeded]'
            rows[0]['answer'] = rows[0]['answer'][:128]
        payload = encode(rows)
        if len(payload) > self.max_chars:
            # Environment outcomes are normally short; fail rather than silently
            # send an unbounded or malformed memory payload.
            raise ValueError('history outcome exceeds character budget')
        text = ('Recent turns from this same game, oldest first. Continue your plan using this history. '
                'Previous reasoning may be mistaken: check it against actual outcomes and the current image.\n'
                '<recent_turns>\n' + payload + '\n</recent_turns>\n\nCurrent observation and feedback:\n'
                + current_feedback)
        return text, len(rows)
