"""Pure reward-to-go credit and strict rollout/turn alignment helpers."""
import bisect
import math


def discounted_returns(rewards, gamma=1.0):
    if not 0 <= gamma <= 1:
        raise ValueError('gamma must be between zero and one')
    out = [0.0] * len(rewards)
    value = 0.0
    for t in reversed(range(len(rewards))):
        reward = float(rewards[t])
        if not math.isfinite(reward):
            raise ValueError('non-finite reward')
        value = reward + gamma * value
        out[t] = value
    return out


def turn_advantages(episodes, gamma=1.0):
    """Leave-one-out baseline at each time index; terminated peers contribute zero.

    No within-group variance normalization: a trajectory's own outcome must not
    enter its baseline or scale. gamma**t targets the discounted start-state
    objective (gamma=1 preserves the undiscounted environment objective).
    """
    if len(episodes) < 2 or any(not e for e in episodes):
        raise ValueError('need at least two nonempty episodes')
    returns = [discounted_returns(e, gamma) for e in episodes]
    totals = [sum(e[t] for e in returns if t < len(e)) for t in range(max(map(len, returns)))]
    return [[gamma ** t * (value - (totals[t] - value) / (len(returns) - 1))
             for t, value in enumerate(e)] for e in returns]


def sampled_advantages(round_start, sampled_indices, advantages):
    """Map sampled target tokens, never prompt/injected tokens, to their turn."""
    if len(round_start) != len(advantages) + 1:
        raise ValueError('reward turns do not match recorded rounds')
    if any(b <= a for a, b in zip(round_start, round_start[1:])):
        raise ValueError('round boundaries must be strictly increasing')
    if any(not math.isfinite(a) for a in advantages):
        raise ValueError('non-finite advantage')
    out = []
    for index in sampled_indices:
        turn = bisect.bisect_right(round_start, index) - 1
        if not 0 <= turn < len(advantages):
            raise ValueError('sampled token outside recorded rounds')
        out.append(advantages[turn])
    return out


class InvalidReplyLoop:
    """Optional terminal truncation after identical consecutive invalid replies.

    Checks at turn boundaries, so engine records remain aligned. This does not
    detect or stop repetition within an individual reasoning generation.
    """
    def __init__(self, limit=0):
        if limit < 0 or limit == 1:
            raise ValueError('invalid-loop limit must be zero or at least two')
        self.limit, self.previous, self.count = limit, None, 0

    def update(self, answer, valid):
        if valid:
            self.previous, self.count = None, 0
            return False
        key = ' '.join(answer.split())
        self.count = self.count + 1 if key == self.previous else 1
        self.previous = key
        return bool(self.limit and self.count >= self.limit)
