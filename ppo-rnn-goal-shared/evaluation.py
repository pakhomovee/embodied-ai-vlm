"""Matched held-out evaluation of target achievement within the horizon."""
import numpy as np

from collection import GOALS, SUCCESS, make_trials


def evaluate_policy(run_trials, params, branches, keys, conditioned):
    status = np.concatenate([status for status, _ in
                             run_trials(params, branches, keys, conditioned, retain=False)])
    goals = np.array([branch.goal for branch in branches])
    reached = status == SUCCESS
    outcomes = {}
    for goal, definition in enumerate(GOALS, 1):
        chosen = goals == goal
        attempts = int(chosen.sum())
        successes = int((chosen & reached).sum())
        outcomes[definition.id] = dict(attempts=attempts, successes=successes,
                                       success_rate=successes / attempts if attempts else None)
    return dict(success_rate=float(reached.mean()), outcomes=outcomes)


def make_evaluator(env, policy, branches, keys):
    trials = make_trials(env, policy, 30)
    return lambda params, conditioned: evaluate_policy(trials, params, branches, keys, conditioned)
