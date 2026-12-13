"""Generate frozen-policy branch points and batched first-outcome trials."""
from pathlib import Path
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rollout-dataset"))
from generate import build_rollouts, load_expert, Config
from goals import GOALS, detect_goal_events, feasible_goals

SUCCESS, FAILURE, TIMEOUT, AMBIGUOUS = range(4)
TRIAL_BATCH = 32


class Branch(NamedTuple):
    state: object
    observation: object
    hidden: object
    goal: int


class Trajectory(NamedTuple):
    hidden: object
    actions: object
    log_probs: object
    length: int
    goal: int


def branch_source(config, env, expert):
    base_episode, _ = build_rollouts(config, env, expert)
    eligibility = jax.jit(jax.vmap(lambda state: feasible_goals(state, config.radius)))

    def branches(episode):
        _, _, (states, observations, hiddens, events, dones) = base_episode(episode)
        events, dones = np.asarray(events), np.asarray(dones)
        periodic = (np.arange(config.base_steps) + 1) % config.trigger_interval == 0
        points = np.flatnonzero(~dones & (periodic | events.any(axis=1)))
        possible = np.asarray(eligibility(states))[points] & ~events[points]
        for index, goal in zip(*np.nonzero(possible)):
            step = points[index]
            yield Branch(jax.tree.map(lambda x: x[step], states),
                         observations[step], hiddens[step, 0], int(goal) + 1)

    return branches


def make_trials(env, policy, horizon):
    env_params = env.default_params

    @jax.jit
    def trials(params, states, observations, hidden, requested, conditioned, keys, valid):
        def step(carry, _):
            states, observations, hidden, keys, active, status, lengths = carry
            splits = jax.vmap(lambda key: jax.random.split(key, 3))(keys)
            hidden, baseline, _ = policy.expert.network.apply(
                policy.expert.params, hidden,
                (observations[None], jnp.zeros((1, observations.shape[0]), dtype=bool)))
            logits = policy.logits_from_hidden(params, hidden, requested)
            logits = jnp.where(conditioned, logits, baseline.logits[0])
            actions = jax.vmap(jax.random.categorical)(splits[:, 1], logits)
            log_probs = jnp.take_along_axis(
                jax.nn.log_softmax(logits), actions[:, None], axis=-1)[:, 0]
            observations, next_states, _, done, _ = jax.vmap(
                env.step, in_axes=(0, 0, 0, None))(splits[:, 2], states, actions, env_params)
            events = jax.vmap(detect_goal_events)(states, next_states)
            count = events.sum(axis=1)
            match = events[jnp.arange(requested.size), requested - 1]
            status = jnp.where(active & (count > 0),
                               jnp.where(count > 1, AMBIGUOUS, jnp.where(match, SUCCESS, FAILURE)),
                               status)
            return (next_states, observations, hidden, splits[:, 0],
                    active & ~done & (count == 0), status, lengths + active), (
                        hidden, actions, log_probs)

        # Once a trial ends, its subsequent batched scan outputs are masked by length.
        final, trace = jax.lax.scan(step, (
            states, observations, hidden, keys, valid,
            jnp.full(requested.shape, TIMEOUT), jnp.zeros_like(requested)), None, length=horizon)
        return final[-2], final[-1], tuple(jnp.swapaxes(x, 0, 1) for x in trace)

    def batches(params, branches, keys, conditioned=True, retain=False):
        for start in range(0, len(branches), TRIAL_BATCH):
            group = branches[start:start + TRIAL_BATCH]
            size = len(group)
            padding = TRIAL_BATCH - size
            stacked = jax.tree.map(lambda *xs: jnp.stack(xs), *(group + [group[-1]] * padding))
            batch_keys = np.pad(keys[start:start + size], ((0, padding), (0, 0)))
            status, lengths, trace = trials(
                params, *stacked, conditioned, batch_keys, jnp.arange(TRIAL_BATCH) < size)
            status = np.asarray(status)[:size]
            retained = {}
            if retain and np.any(status == SUCCESS):
                indices = np.flatnonzero(status == SUCCESS)
                lengths, *rows = jax.device_get((lengths[indices], *(x[indices] for x in trace)))
                retained = {i: Trajectory(*row, int(length), group[i].goal)
                            for i, length, row in zip(indices, lengths, zip(*rows))}
            for i, (branch, result) in enumerate(zip(group, status)):
                yield branch.goal, int(result), retained.get(i)

    return batches
