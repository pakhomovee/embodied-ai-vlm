"""Train a goal adapter from paired Craftax rollout branches."""

import json
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic

import jax
import jax.numpy as jnp
import numpy as np
import optax
from data import (
    DATASET,
    GOAL_IDS,
    NEUTRAL,
    goals,
    live_groups,
    rollouts,
    saved_groups,
    split_saved,
    training_examples,
)
from flax import serialization
from policy import GoalPolicy

ROOT = Path(__file__).resolve().parent


@dataclass
class Config:
    out: Path = ROOT / "artifacts"
    seed: int = 0
    architecture: str = "film"
    dropout: float = 0.1
    weight_decay: float = 1e-4
    learning_rate: float = 1e-3
    imitation_weight: float = 1.0
    contrastive_weight: float = 1.0
    alpha: float = 0.5
    beta: float = 0.0
    weight_clip: float = 10.0
    updates_per_round: int = 100
    batch_size: int = 128
    pair_batch_size: int = 128
    live_rounds: int = 21
    live_episodes_per_round: int = 20
    validation_fraction: float = 0.1
    replay_max_groups: int | None = None
    eval_trials: int = 200
    eval_steps: int = 30
    eval_every_rounds: int = 3
    rollout: rollouts.Config = field(default_factory=lambda: rollouts.Config(base_steps=300, branch_steps=30, trigger_interval=30))


def make_loss(adapter, config):
    def loss(params, examples, pairs, frequencies, key, training):
        k1, k2 = jax.random.split(key)
        logits = adapter.apply(params, examples.hidden, examples.actor_hidden, examples.logits, examples.goals, training=training, rngs={"dropout": k1})
        ce = optax.softmax_cross_entropy_with_integer_labels(logits, examples.actions)
        base_p = jnp.take_along_axis(jax.nn.softmax(examples.logits), examples.actions[:, None], axis=-1)[:, 0]
        weights = frequencies[examples.actions] ** (-config.alpha) * (1 - base_p) ** config.beta
        weights = jnp.minimum(weights / jnp.maximum(weights.mean(), 1e-12), config.weight_clip)
        imitation = (weights * ce).sum() / jnp.maximum(weights.sum(), 1e-12)
        h = jnp.broadcast_to(pairs.hidden[:, None], (*pairs.goals.shape, pairs.hidden.shape[-1]))
        z = jnp.broadcast_to(pairs.actor_hidden[:, None], (*pairs.goals.shape, pairs.actor_hidden.shape[-1]))
        logits = adapter.apply(params, h, z, jnp.broadcast_to(pairs.logits[:, None], (*pairs.goals.shape, pairs.logits.shape[-1])), pairs.goals, training=training, rngs={"dropout": k2})
        scores = jnp.take_along_axis(logits, pairs.actions[:, None], axis=-1)
        margin = scores[:, 0, 0] + scores[:, 1, 1] - scores[:, 0, 1] - scores[:, 1, 0]
        contrastive = jax.nn.softplus(-margin).mean()
        return config.imitation_weight * imitation + config.contrastive_weight * contrastive, (imitation, contrastive)
    return loss


def goal_index(goals_array):
    values = np.asarray(goals_array)
    return {int(goal): np.flatnonzero((values == goal).any(axis=1) if values.ndim == 2 else values == goal) for goal in np.unique(values)}


def balanced_indices(index, size, rng):
    chosen = rng.choice(list(index), size=size)
    result = np.empty(size, dtype=np.int64)
    for goal in np.unique(chosen):
        mask = chosen == goal
        result[mask] = rng.choice(index[int(goal)], size=int(mask.sum()))
    return result


def wilson(successes, n):
    if not n:
        return [0.0, 0.0]
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n))/denominator
    radius = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n))/denominator
    return [float(center-radius), float(center+radius)]


def evaluate(env, policy, checkpoints, groups, steps, seed, min_trials):
    trials = [(group, branch.goal + 1) for group in groups for branch in group.branches]
    if not trials or steps == 0:
        return []
    trial_rng = np.random.default_rng(seed)
    trials = [trials[i] for i in trial_rng.choice(len(trials), size=min_trials, replace=len(trials) < min_trials)]
    goal_ids = jnp.array([goal for _, goal in trials])
    states = jax.tree.map(
        lambda *leaves: jnp.stack(leaves), *(g.state for g, _ in trials)
    )
    hidden = jnp.stack([group.hidden for group, _ in trials])
    obs = jax.vmap(env.get_obs)(states)
    initial = jnp.zeros(goal_ids.shape, dtype=bool)

    @jax.jit
    def rollout(params, requested_goals):
        def step(carry, _):
            obs, states, hidden, key, finished, success = carry
            key, action_key, env_key = jax.random.split(key, 3)
            actions, hidden = policy.act(
                params, obs, initial, hidden, action_key, requested_goals
            )
            keys = jax.random.split(env_key, len(trials))
            obs, next_states, _, done, _ = jax.vmap(
                env.step,
                in_axes=(0, 0, 0, None),
            )(keys, states, actions, env.default_params)
            events = jax.vmap(goals.detect_goal_events)(states, next_states)
            event_count = events.sum(axis=-1)
            target_hit = jnp.take_along_axis(events, (goal_ids - 1)[:, None], axis=-1)[
                :, 0
            ]
            success = success | (~finished & (event_count == 1) & target_hit)
            finished = finished | (event_count > 0) | done
            return (obs, next_states, hidden, key, finished, success), None

        start = (obs, states, hidden, jax.random.PRNGKey(seed), initial, initial)
        return jax.lax.scan(step, start, None, length=steps)[0][-1]

    neutral = np.asarray(rollout(checkpoints[0][1], jnp.full_like(goal_ids, NEUTRAL)))
    results = []
    for update, params in checkpoints:
        conditioned = np.asarray(rollout(params, goal_ids))
        per_goal = {}
        for goal in np.unique(np.asarray(goal_ids)):
            mask = np.asarray(goal_ids) == goal
            n, hits = int(mask.sum()), int(conditioned[mask].sum())
            per_goal[str(int(goal))] = {"trials": n, "successes": hits, "rate": hits/n, "wilson_95": wilson(hits, n)}
        n, hits, base_hits = len(trials), int(conditioned.sum()), int(neutral.sum())
        results.append({"update": update, "trials": n, "conditioned_successes": hits, "conditioned_rate": hits/n, "conditioned_wilson_95": wilson(hits, n), "neutral_successes": base_hits, "neutral_rate": base_hits/n, "neutral_wilson_95": wilson(base_hits, n), "per_goal": per_goal})
    return results


def run(config: Config):
    if not 0 < config.validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    env, expert = rollouts.load_expert(config.rollout)
    policy = GoalPolicy(expert, env.num_actions, config.architecture, config.dropout)
    params = policy.init_adapter(jax.random.PRNGKey(config.seed))
    count = sum(x.size for x in jax.tree.leaves(params))
    assert set(params["params"]) == {"Embed_0", "Dense_0", "Dense_1", "film"}
    print(f"Trainable adapter and embedding parameters: {count}; expert is excluded from optimizer", flush=True)
    optimizer = optax.adamw(config.learning_rate, weight_decay=config.weight_decay)
    opt_state = optimizer.init(params)
    loss = make_loss(policy.adapter, config)
    @jax.jit
    def update(params, opt_state, examples, pairs, freq, key):
        (_, losses), gradients = jax.value_and_grad(loss, has_aux=True)(params, examples, pairs, freq, key, True)
        updates, opt_state = optimizer.update(gradients, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, losses
    validate = jax.jit(lambda p, e, pairs, f, k: loss(p, e, pairs, f, k, False)[1])
    rng = np.random.default_rng(config.seed)
    base_episode, branches = rollouts.build_rollouts(config.rollout, env, expert)
    collect = lambda episodes: live_groups(config.rollout, base_episode, branches, episodes)
    total = config.live_rounds * config.live_episodes_per_round
    episode_order = rng.permutation(total)
    held_ids = set(episode_order[:max(1, round(total * config.validation_fraction))].tolist())
    held_out = collect(sorted(held_ids))
    val_examples, val_pairs = training_examples(held_out, policy)
    val_action_index, val_pair_index = goal_index(val_examples.goals), goal_index(val_pairs.goals)
    groups, history, loss_history, evaluations = [], [], [], []
    counts = None
    step, best = 0, -1.0
    config.out.mkdir(parents=True, exist_ok=True)
    for round_index in range(config.live_rounds):
        ids = range(round_index * config.live_episodes_per_round, (round_index + 1) * config.live_episodes_per_round)
        new = collect([i for i in ids if i not in held_ids])
        groups.extend(new)
        if config.replay_max_groups is not None:
            groups = groups[-config.replay_max_groups:]
        examples, pairs = training_examples(groups, policy)
        action_index, pair_index = goal_index(examples.goals), goal_index(pairs.goals)
        freq = np.bincount(np.asarray(examples.actions), minlength=env.num_actions).astype(float)
        freq = np.maximum(freq / max(freq.sum(), 1), 1e-12)
        if counts is None:
            counts = np.zeros(len(examples.goals), dtype=np.int64)
        elif len(counts) < len(examples.goals) and config.replay_max_groups is None:
            counts = np.pad(counts, (0, len(examples.goals) - len(counts)))
        elif len(counts) != len(examples.goals) or config.replay_max_groups is not None:
            counts = np.zeros(len(examples.goals), dtype=np.int64)
        round_losses = []
        for _ in range(config.updates_per_round):
            ai = balanced_indices(action_index, config.batch_size, rng)
            pi = balanced_indices(pair_index, config.pair_batch_size, rng)
            np.add.at(counts, ai, 1)
            key = jax.random.PRNGKey(int(rng.integers(2**31)))
            params, opt_state, losses = update(params, opt_state, examples.take(ai), pairs.take(pi), jnp.asarray(freq), key)
            imitation, contrastive = map(float, losses)
            step += 1
            row = {"update": step, "imitation_loss": imitation, "contrastive_loss": contrastive, "mean_sampled_count": float(counts[ai].mean()), "buffer_size": len(examples.goals)}
            loss_history.append(row)
            round_losses.append((imitation, contrastive))
            print(json.dumps(row), flush=True)
        vi = balanced_indices(val_action_index, max(1024, config.batch_size), rng)
        vp = balanced_indices(val_pair_index, max(1024, config.pair_batch_size), rng)
        vl = validate(params, val_examples.take(vi), val_pairs.take(vp), jnp.asarray(freq), jax.random.PRNGKey(config.seed))
        mean = np.mean(round_losses, axis=0)
        row = {"round": round_index + 1, "groups": len(groups), "actions": len(examples.goals), "pairs": len(pairs.goals), "imitation_loss": float(mean[0]), "contrastive_loss": float(mean[1]), "validation_imitation_loss": float(vl[0]), "validation_contrastive_loss": float(vl[1])}
        history.append(row)
        if (round_index + 1) % config.eval_every_rounds == 0:
            result = evaluate(env, policy, [(step, params)], held_out, config.eval_steps, config.seed, config.eval_trials)[0]
            result["round"] = round_index + 1
            evaluations.append(result)
            if result["conditioned_rate"] > best:
                best = result["conditioned_rate"]
                (config.out / "best_adapter.msgpack").write_bytes(serialization.to_bytes(params))
        (config.out / "adapter.msgpack").write_bytes(serialization.to_bytes(params))
        metrics = {"config": __import__("dataclasses").asdict(config), "goal_ids": GOAL_IDS, "held_out_episodes": sorted(held_ids), "rounds": history, "loss_history": loss_history, "evaluation_history": evaluations}
        (config.out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
        print(json.dumps(row), flush=True)
    return metrics


if __name__ == "__main__":
    run(Config())
