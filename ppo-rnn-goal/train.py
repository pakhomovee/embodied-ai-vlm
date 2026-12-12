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
    source: str = "auto"  # "saved" or "live" forces that source.
    dataset: Path = DATASET / "data"
    out: Path = ROOT / "artifacts"
    seed: int = 0
    updates_per_round: int = 300
    batch_size: int = 128
    learning_rate: float = 0.001
    contrastive_weight: float = 1.0
    live_rounds: int = 3
    live_episodes_per_round: int = 4
    live_eval_episodes: int = 2
    eval_steps: int = 30
    eval_every: int = (
        0  # Record intermediate checkpoints every N updates when positive.
    )
    max_train_seconds: float | None = (
        None  # Stop between rounds and reserve time for evaluation.
    )
    rollout: rollouts.Config = field(
        default_factory=lambda: rollouts.Config(
            base_steps=300,
            branch_steps=30,
            trigger_interval=30,
        )
    )


def make_update(adapter, optimizer, contrastive_weight):
    def loss(params, examples, pairs):
        logits = adapter.apply(params, examples.hidden, examples.logits, examples.goals)
        imitation = optax.softmax_cross_entropy_with_integer_labels(
            logits, examples.actions
        ).mean()

        hidden = jnp.broadcast_to(
            pairs.hidden[:, None], (*pairs.goals.shape, pairs.hidden.shape[-1])
        )
        logits = adapter.apply(params, hidden, pairs.logits[:, None], pairs.goals)
        scores = jnp.take_along_axis(logits, pairs.actions[:, None], axis=-1)
        # Compare the demonstrated goal-action assignments with the swapped assignments.
        margin = scores[:, 0, 0] + scores[:, 1, 1] - scores[:, 0, 1] - scores[:, 1, 0]
        contrastive = jax.nn.softplus(-margin).mean()
        return imitation + contrastive_weight * contrastive, (imitation, contrastive)

    @jax.jit
    def update(params, opt_state, examples, pairs):
        (_, losses), gradients = jax.value_and_grad(loss, has_aux=True)(
            params, examples, pairs
        )
        updates, opt_state = optimizer.update(gradients, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, losses

    return update


def evaluate(env, policy, checkpoints, groups, steps, seed):
    trials = [(group, branch.goal + 1) for group in groups for branch in group.branches]
    if not trials or steps == 0:
        return []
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

    neutral = int(rollout(checkpoints[0][1], jnp.full_like(goal_ids, NEUTRAL)).sum())
    return [
        {
            "update": update,
            "trials": len(trials),
            "conditioned_successes": int(rollout(params, goal_ids).sum()),
            "neutral_successes": neutral,
        }
        for update, params in checkpoints
    ]


def save_run(config, params, source, rounds, losses, held_out=(), evaluation=()):
    metrics = {
        "source": source,
        "base_checkpoint": config.rollout.checkpoint,
        "goal_ids": GOAL_IDS,
        "rounds": rounds,
        "loss_history": losses,
        "held_out_episodes": sorted({group.episode for group in held_out}),
        "evaluation": (
            {key: value for key, value in evaluation[-1].items() if key != "update"}
            if evaluation
            else None
        ),
        "evaluation_history": list(evaluation),
    }
    config.out.mkdir(parents=True, exist_ok=True)
    for filename, contents in (
        ("adapter.msgpack", serialization.to_bytes(params)),
        ("metrics.json", (json.dumps(metrics, indent=2) + "\n").encode()),
    ):
        dest = config.out / filename
        temp = dest.with_suffix(".tmp")
        temp.write_bytes(contents)
        temp.replace(dest)
    return metrics


def run(config: Config):
    start = monotonic()
    if config.source not in ("auto", "saved", "live"):
        raise ValueError(f"Unknown rollout source {config.source!r}")
    if config.updates_per_round < 1 or config.batch_size < 1:
        raise ValueError("updates_per_round and batch_size must be positive.")
    use_saved = config.source == "saved" or (
        config.source == "auto" and (config.dataset / "records.jsonl").exists()
    )
    source = "saved" if use_saved else "live"
    env, expert = rollouts.load_expert(config.rollout)
    policy = GoalPolicy(expert, env.num_actions)
    params = policy.init_adapter(jax.random.PRNGKey(config.seed))
    optimizer = optax.adam(config.learning_rate)
    opt_state = optimizer.init(params)
    update = make_update(policy.adapter, optimizer, config.contrastive_weight)
    rng = np.random.default_rng(config.seed)

    if use_saved:
        train, held_out = split_saved(
            list(saved_groups(config.dataset, config.rollout, env, expert)),
            rng,
        )
        training_rounds = iter((train,))
    else:
        base_episode, branches = rollouts.build_rollouts(config.rollout, env, expert)

        def collect(episodes):
            return live_groups(config.rollout, base_episode, branches, episodes)

        total = config.live_rounds * config.live_episodes_per_round
        training_rounds = (
            collect(range(start, start + config.live_episodes_per_round))
            for start in range(0, total, config.live_episodes_per_round)
        )
        held_out = []

    history, loss_history = [], []
    checkpoints = [(0, params)] if config.eval_every > 0 else []
    step = 0
    for round_number, groups in enumerate(training_rounds, 1):
        examples, pairs = training_examples(groups, policy)
        round_losses = []
        for _ in range(config.updates_per_round):
            action_indices = rng.integers(len(examples.goals), size=config.batch_size)
            pair_indices = rng.integers(len(pairs.goals), size=config.batch_size)
            action_batch = examples.take(action_indices)
            pair_batch = pairs.take(pair_indices)
            params, opt_state, losses = update(
                params, opt_state, action_batch, pair_batch
            )
            round_losses.append(losses)
            step += 1
            if config.eval_every > 0 and step % config.eval_every == 0:
                checkpoints.append((step, params))

        loss_history.extend(
            {
                "update": update_number,
                "imitation_loss": float(imitation),
                "contrastive_loss": float(contrastive),
            }
            for update_number, (imitation, contrastive) in enumerate(
                jax.device_get(round_losses), step - len(round_losses) + 1
            )
        )
        imitation = loss_history[-1]["imitation_loss"]
        contrastive = loss_history[-1]["contrastive_loss"]
        history.append(
            {
                "groups": len(groups),
                "actions": len(examples.goals),
                "pairs": len(pairs.goals),
                "imitation_loss": imitation,
                "contrastive_loss": contrastive,
            }
        )
        print(
            f"Round {round_number} ({source})  "
            f"imitation {imitation:.3f}  contrastive {contrastive:.3f}  "
            f"elapsed {monotonic() - start:.1f} s",
            flush=True,
        )
        if config.max_train_seconds is not None:
            save_run(config, params, source, history, loss_history)
            if monotonic() - start >= config.max_train_seconds:
                break

    if not use_saved:
        held_out = collect(range(total, total + config.live_eval_episodes))
    if not checkpoints or checkpoints[-1][0] != step:
        checkpoints.append((step, params))
    evaluation_history = evaluate(
        env, policy, checkpoints, held_out, config.eval_steps, config.seed
    )
    metrics = save_run(
        config, params, source, history, loss_history, held_out, evaluation_history
    )
    print(f"Held-out goal completion {metrics['evaluation']}", flush=True)
    return metrics


if __name__ == "__main__":
    run(Config())
