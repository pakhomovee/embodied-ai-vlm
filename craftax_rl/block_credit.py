"""Generalized advantage estimation for fixed-length actor-critic blocks."""
import math


def gae(rewards, values, terminated, bootstrap, gamma=0.99, lam=0.95):
    """One lane, T transitions. Block boundaries bootstrap; true terminals do not.

    A reset may occur after any terminal inside the block. Its value must never
    leak into the preceding episode's target. Returns (advantages, value targets).
    """
    if not (0 <= gamma <= 1 and 0 <= lam <= 1):
        raise ValueError('gamma and lambda must be in [0, 1]')
    if not (len(rewards) == len(values) == len(terminated)) or not rewards:
        raise ValueError('need equal, nonempty transition arrays')
    if not all(math.isfinite(float(x)) for x in [*rewards, *values, bootstrap]):
        raise ValueError('rewards and values must be finite')
    advantages = [0.] * len(rewards)
    carry, next_value = 0., float(bootstrap)
    for t in reversed(range(len(rewards))):
        continuation = 0. if terminated[t] else 1.
        delta = rewards[t] + gamma * continuation * next_value - values[t]
        carry = delta + gamma * lam * continuation * carry
        advantages[t] = carry
        next_value = values[t]
    return advantages, [a + v for a, v in zip(advantages, values)]
