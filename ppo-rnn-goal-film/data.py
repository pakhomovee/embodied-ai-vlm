"""Load replayable branch groups or stream them directly from rollout-dataset."""

import json
import sys
from collections import defaultdict
from dataclasses import replace
from itertools import combinations
from operator import itemgetter
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

DATASET = Path(__file__).resolve().parents[1] / "rollout-dataset"
sys.path.insert(0, str(DATASET))
import generate as rollouts
import goals

GOAL_IDS = {"neutral": 0, **{goal.id: i + 1 for i, goal in enumerate(goals.GOALS)}}
NEUTRAL = GOAL_IDS["neutral"]


def saved_groups(directory, config: rollouts.Config, env, expert):
    """Replay native observations and recover the original pre-branch GRU carry."""
    with (directory / "records.jsonl").open() as file:
        records = [json.loads(line) for line in file if line.strip()]
    settings = json.loads((directory / "stats.json").read_text())["config"]
    # Use the configured checkpoint path. The path in stats may be from another machine.
    config = replace(
        config,
        seed=settings["seed"],
        base_steps=settings["base_steps"],
        temperature=settings["temperature"],
        action_weights=settings["action_weights"],
    )
    by_episode = defaultdict(lambda: defaultdict(list))
    for record in records:
        by_episode[record["rng_info"]["episode"]][record["state_id"]].append(record)

    base_episode, _ = rollouts.build_rollouts(config, env, expert)
    step = jax.jit(
        lambda key, state, action: env.step(key, state, action, env.default_params)
    )
    with np.load(directory / "states.npz", allow_pickle=False) as checkpoints:
        for episode, groups in by_episode.items():
            _, reset_key, (states, observations, hiddens, _, _) = base_episode(episode)
            leaf_count = len(jax.tree.leaves(states))
            for state_id, siblings in groups.items():
                record = siblings[0]
                t = record["base_step"] - 1
                state = jax.tree.map(itemgetter(t), states)
                leaves = (checkpoints[f"{state_id}_{i}"] for i in range(leaf_count))
                saved_state = jax.tree.unflatten(jax.tree.structure(state), leaves)
                if rollouts.state_hash(state) != rollouts.state_hash(
                    saved_state
                ) or not np.array_equal(reset_key, record["rng_info"]["reset_key"]):
                    raise ValueError(
                        f"{state_id}: base replay differs from saved state. "
                        "Use the original checkpoint and runtime, or generate live."
                    )

                branches = []
                for record in siblings:
                    actions = np.asarray(record["actions"], dtype=np.int32)
                    keys = np.asarray(record["rng_info"]["step_keys"], dtype=np.uint32)
                    obs, current = [observations[t]], state
                    for action, key in zip(actions, keys, strict=True):
                        next_obs, current, _, _, _ = step(key, current, action)
                        obs.append(next_obs)
                    if rollouts.state_hash(current) != record["final_state_hash"]:
                        raise ValueError(
                            f"{state_id}: branch replay differs from the saved rollout."
                        )
                    branches.append(
                        rollouts.Branch(
                            GOAL_IDS[record["goal_id"]] - 1,
                            actions,
                            np.asarray(record["rewards"]),
                            jnp.stack(obs),
                            keys,
                            None,
                        )
                    )
                yield rollouts.BranchGroup(
                    episode,
                    t,
                    state,
                    hiddens[t, 0],
                    np.array(
                        [
                            goal.id in siblings[0]["feasible_goals_at_branch"]
                            for goal in goals.GOALS
                        ]
                    ),
                    reset_key,
                    jnp.asarray(
                        siblings[0]["rng_info"]["branch_key"], dtype=jnp.uint32
                    ),
                    tuple(branches),
                )


def live_groups(config: rollouts.Config, base_episode, branches, episodes):
    return [
        group
        for group in rollouts.iter_branch_groups(
            config, base_episode, branches, episodes
        )
        if group is not None
    ]


def split_saved(groups, rng):
    """Hold out entire base episodes when possible, keeping sibling paths together."""
    episodes = sorted({group.episode for group in groups})
    if len(episodes) > 1:
        held_out = rng.choice(episodes)
        return (
            [group for group in groups if group.episode != held_out],
            [group for group in groups if group.episode == held_out],
        )
    if len(groups) > 1:
        index = rng.integers(len(groups))
        return groups[:index] + groups[index + 1 :], [groups[index]]
    return groups, []


class Examples(NamedTuple):
    hidden: jax.Array
    logits: jax.Array
    actor_hidden: jax.Array
    goals: jax.Array
    actions: jax.Array

    def take(self, indices):
        return Examples(*(column[indices] for column in self))


def training_examples(groups, policy):
    """Extract action targets and pairs at the first differing action of sibling paths."""

    def scan(hidden, observations):
        def step(carry, obs):
            carry, logits, _ = policy.base_step(carry, obs, resets)
            return carry, (carry, logits)

        resets = jnp.zeros(hidden.shape[0], dtype=bool)
        return jax.lax.scan(step, hidden, observations)[1]

    encode = jax.jit(scan)
    action_examples, pair_examples = [], []
    for group in groups:
        branches = group.branches
        paths = [np.asarray(branch.observations[:-1]) for branch in branches]
        # Bucket shapes to avoid compiling a different encoder for each group.
        time = 1 << (max(map(len, paths)) - 1).bit_length()
        width = 1 << (len(paths) - 1).bit_length()
        obs = np.zeros((time, width, paths[0].shape[-1]), dtype=paths[0].dtype)
        for i, path in enumerate(paths):
            obs[: len(path), i] = path
        initial_hidden = jnp.broadcast_to(group.hidden, (width, group.hidden.shape[-1]))
        features, logits = map(np.asarray, encode(initial_hidden, obs))

        for i, branch in enumerate(branches):
            steps = len(branch.actions)
            action_examples.append(
                Examples(
                    features[:steps, i],
                    logits[:steps, i],
                    np.asarray(policy.actor_hidden(features[:steps, i])),
                    np.full(steps, branch.goal + 1, dtype=np.int32),
                    branch.actions,
                )
            )

        for i, j in combinations(range(len(branches)), 2):
            a, b = branches[i], branches[j]
            if a.goal == b.goal:
                continue
            for t, (a_action, b_action) in enumerate(zip(a.actions, b.actions)):
                if not np.array_equal(paths[i][t], paths[j][t]):
                    break
                if a_action != b_action:
                    pair_examples.append(
                        Examples(
                            features[t : t + 1, i],
                            logits[t : t + 1, i],
                            np.asarray(policy.actor_hidden(features[t : t + 1, i])),
                            np.array([[a.goal + 1, b.goal + 1]], dtype=np.int32),
                            np.array([[a_action, b_action]], dtype=np.int32),
                        )
                    )
                    break

    if not action_examples or not pair_examples:
        raise ValueError(
            "No sibling branches with differing actions at a shared observation. "
            "Generate more base episodes or use a larger rollout dataset."
        )

    def stack(examples):
        return Examples(
            *(jnp.asarray(np.concatenate(column)) for column in zip(*examples))
        )

    return stack(action_examples), stack(pair_examples)
