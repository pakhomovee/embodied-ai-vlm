"""Success-only PPO-style updates for the goal-conditioned actor."""
from collections import deque
from dataclasses import dataclass
import json
import os
from pathlib import Path
from time import monotonic

from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax

import collection
from policy import GoalPolicy


@dataclass
class Config:
    out: Path = Path(__file__).resolve().parent / "artifacts"
    seed: int = 0
    rounds: int = 21
    episodes_per_round: int = 20
    rollouts_per_goal: int = 4
    updates: int = 100
    batch_size: int = 64
    eval_trials: int = 200
    base_steps: int = 300


def make_update(policy):
    optimizer = optax.adamw(0.001, weight_decay=0.0001)

    def loss(params, hidden, actions, old_logp, lengths, goals):
        logp = jax.nn.log_softmax(policy.logits_from_hidden(params, hidden, goals[:, None]))
        baseline = jax.nn.log_softmax(policy.logits_from_hidden(params, hidden, 0))
        kl = jnp.sum(jnp.exp(logp) * (logp - baseline), axis=-1)
        sampled = jnp.take_along_axis(logp, actions[..., None], axis=-1)[..., 0]
        ratio = jnp.exp(sampled - old_logp)
        mask = jnp.arange(actions.shape[1]) < lengths[:, None]
        weights = jax.lax.rsqrt(lengths.astype(jnp.float32))

        def average(values):
            per_trajectory = jnp.where(mask, values, 0).sum(axis=1) / lengths
            return jnp.sum(weights * per_trajectory) / weights.sum()

        ppo = average(-jnp.minimum(ratio, jnp.clip(ratio, 0.8, 1.2)))
        mean_kl = average(kl)
        total = ppo + 0.01 * mean_kl
        return total, {"loss": total, "ppo": ppo, "kl": mean_kl,
                       "ratio_above_1.2": average(ratio > 1.2)}

    @jax.jit
    def update(params, state, batch):
        (_, metrics), grads = jax.value_and_grad(loss, has_aux=True)(params, *batch)
        updates, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, updates), state, metrics

    return optimizer, update


def update_pauses(paused, history):
    rates = {goal: np.mean(rows) for goal, rows in history.items() if len(rows) >= 30}
    if len(rates) >= 2:
        median = np.median(list(rates.values()))
        for goal, rate in rates.items():
            gap = rate - median
            if gap > 0.15:
                paused.add(goal)
            elif gap <= 0.05:
                paused.discard(goal)


def keys(rng, size):
    return rng.integers(0, 2**32, size=(size, 2), dtype=np.uint32)


def summarize(counts, retained, sampled, sampled_steps):
    report = {}
    for goal, definition in enumerate(collection.GOALS, 1):
        success, failure, timeout, ambiguous = map(int, counts[goal])
        attempts = success + failure + timeout + ambiguous
        report[definition.id] = dict(
            attempts=attempts, successes=success, failures=failure, timeouts=timeout,
            ambiguous=ambiguous, retained=int(retained[goal]),
            training_trajectories_drawn=int(sampled[goal]),
            training_samples_drawn=int(sampled_steps[goal]),
            success_rate=success / attempts if attempts else None)
    return report


def run(config):
    config.out.mkdir(parents=True, exist_ok=True)
    rollout = collection.Config(seed=config.seed, base_steps=config.base_steps,
                                trigger_interval=15, radius=7)
    env, expert = collection.load_expert(rollout)
    num_goals = len(collection.GOALS) + 1
    policy = GoalPolicy(expert, num_goals)
    params = policy.init(jax.random.PRNGKey(config.seed))
    optimizer, update = make_update(policy)
    state = optimizer.init(params)
    branches = collection.branch_source(rollout, env, expert)
    collect = collection.make_trials(env, policy, 20)
    evaluate = collection.make_trials(env, policy, 30)
    rng = np.random.default_rng(config.seed)
    ids = np.arange(config.rounds * config.episodes_per_round)
    held_out = set(rng.choice(ids, max(1, round(len(ids) * 0.1)), replace=False))
    validation_pool = [branch for episode in sorted(held_out) for branch in branches(int(episode))]
    if not validation_pool:
        raise RuntimeError("No eligible held-out branches")
    trial_indices = rng.choice(len(validation_pool), config.eval_trials,
                               replace=len(validation_pool) < config.eval_trials)
    validation = [validation_pool[i] for i in trial_indices]
    del validation_pool
    validation_keys = keys(rng, len(validation))
    history = {goal: deque(maxlen=100) for goal in range(1, num_goals)}
    paused = set()
    best = -1
    zeros = np.zeros(num_goals, dtype=int)

    def log(row):
        with (config.out / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")

    log({"held_out_episodes": sorted(map(int, held_out)), "devices": str(jax.devices())})
    for round_number, episode_ids in enumerate(np.array_split(ids, config.rounds), 1):
        started = monotonic()
        counts = np.zeros((num_goals, 4), dtype=int)
        retained, sampled, sampled_steps = zeros.copy(), zeros.copy(), zeros.copy()
        successful = []
        snapshot = params
        for episode in episode_ids:
            if episode in held_out:
                continue
            trials = [branch for branch in branches(int(episode))
                      if branch.goal not in paused or round_number % 3 == 0
                      for _ in range(config.rollouts_per_goal)]
            for goal, outcome, trajectory in collect(snapshot, trials, keys(rng, len(trials)), retain=True):
                counts[goal, outcome] += 1
                history[goal].append(outcome == collection.SUCCESS)
                if trajectory is not None:
                    successful.append(trajectory)
                    retained[goal] += 1

        for step in range(config.updates if successful else 0):
            indices = rng.integers(len(successful), size=config.batch_size)
            batch = tuple(np.stack(column) for column in zip(*(successful[i] for i in indices)))
            params, state, metrics = update(params, state, batch)
            np.add.at(sampled, batch[-1], 1)
            np.add.at(sampled_steps, batch[-1], batch[-2])
            log({"round": round_number, "update": step + 1,
                 **{name: float(value) for name, value in metrics.items()}})
        del successful
        previously_paused = sorted(paused)
        update_pauses(paused, history)
        report = {"round": round_number, "seconds": monotonic() - started,
                  "paused_at_start": previously_paused, "paused_next": sorted(paused),
                  "training": summarize(counts, retained, sampled, sampled_steps),
                  "rolling": {collection.GOALS[g - 1].id: {"attempts": len(rows),
                              "success_rate": float(np.mean(rows)) if rows else None}
                              for g, rows in history.items()}}
        if round_number % 3 == 0:
            report["validation"] = {}
            for name, conditioned in (("conditioned", True), ("neutral", False)):
                results = np.zeros_like(counts)
                for goal, outcome, _ in evaluate(params, validation, validation_keys, conditioned):
                    results[goal, outcome] += 1
                rate = float(results[:, collection.SUCCESS].sum() / len(validation))
                report["validation"][name] = {
                    "success_rate": rate, "outcomes": summarize(results, zeros, zeros, zeros)}
                if conditioned and rate > best:
                    best = rate
                    (config.out / "best.msgpack").write_bytes(serialization.to_bytes(params))
                    report["best_checkpoint"] = True
        (config.out / "latest.msgpack").write_bytes(serialization.to_bytes(params))
        log(report)
        print(f"Round {round_number}: {len(episode_ids) - len(set(episode_ids) & held_out)} "
              f"base episodes, {counts.sum()} attempts, {retained.sum()} successes, "
              f"{monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    config = Config()
    if "SLURM_JOB_ID" in os.environ:
        config.out = (Path("/work/ullmann4/embodied-ai-vlm/ppo-rnn-goal-v3/runs")
                      / os.environ["SLURM_JOB_ID"])
    print(f"JAX {jax.__version__}, devices {jax.devices()}, output {config.out}", flush=True)
    run(config)
