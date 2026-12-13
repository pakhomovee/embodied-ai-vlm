"""Shared on-policy trainer for the v4 and v5 experiments."""
from collections import deque
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from time import monotonic

from flax import serialization
import jax
import numpy as np

import collection
from evaluation import make_evaluator
from losses import group_rewards, make_update


@dataclass
class Config:
    out: Path
    seed: int = 0
    rounds: int = 21
    episodes_per_round: int = 20
    rollouts_per_goal: int = 12
    updates: int = 100
    batch_size: int = 64
    eval_trials: int = 200
    base_steps: int = 300
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    eval_interval: int = 3


def keys(rng, size):
    return rng.integers(0, 2**32, size=(size, 2), dtype=np.uint32)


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


def save(path, params):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(serialization.to_bytes(params))
    temporary.replace(path)


def load(path, template):
    return serialization.from_bytes(template, path.read_bytes())


def describe_outcomes(counts, exposure, transitions):
    report = {}
    for goal, definition in enumerate(collection.GOALS, 1):
        report[definition.id] = {}
        for feasible, label in enumerate(("infeasible", "feasible")):
            successes, failures, timeouts = map(int, counts[feasible, goal])
            retained, steps, penalties, sampled, sampled_steps = map(int, exposure[feasible, goal])
            initially_infeasible, initially_feasible, reclassified = map(int, transitions[goal])
            attempts = successes + failures + timeouts
            report[definition.id][label] = dict(
                attempts=attempts, successes=successes, failures=failures, timeouts=timeouts,
                retained=retained, steps=steps, penalized_steps=penalties,
                penalty_rate=penalties / steps if steps else None,
                sampled=sampled, sampled_steps=sampled_steps,
                success_rate=successes / attempts if attempts else None)
        report[definition.id]["groups"] = dict(initially_feasible=initially_feasible,
                                               initially_infeasible=initially_infeasible,
                                               reclassified=reclassified)
    return report


def run(config, policy_factory, branch_source=collection.branch_source,
        trial_factory=collection.make_trials, update_factory=make_update,
        evaluator_factory=make_evaluator):
    started = monotonic()
    config.out.mkdir(parents=True, exist_ok=True)
    env, expert = collection.load_expert(collection.Config(seed=config.seed))
    rollout = collection.Config(seed=config.seed, base_steps=config.base_steps,
                                trigger_interval=15, radius=7)
    num_goals = len(collection.GOALS) + 1
    policy = policy_factory(expert, num_goals)
    params = policy.init(jax.random.PRNGKey(config.seed))
    optimizer, update = update_factory(policy, config)
    optimizer_state = optimizer.init(params)
    branches = branch_source(rollout, env, expert)
    collect = trial_factory(env, policy, collection.HORIZON)

    validation_rng, branch_rng, rollout_rng, update_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence(config.seed).spawn(4))
    ids = np.arange(config.rounds * config.episodes_per_round)
    held_out = set(validation_rng.choice(ids, max(1, round(len(ids) * 0.1)), replace=False))
    pool = [branch for episode in sorted(held_out) for branch in branches(int(episode), validation_rng)
            if branch.feasible]
    if not pool:
        raise RuntimeError("No feasible held-out trials")
    validation = [pool[i] for i in validation_rng.choice(
        len(pool), config.eval_trials, replace=len(pool) < config.eval_trials)]
    del pool
    validation_keys = keys(validation_rng, len(validation))
    evaluate = evaluator_factory(env, policy, validation, validation_keys)
    history = {goal: deque(maxlen=100) for goal in range(1, num_goals)}
    paused = set()

    with (config.out / "metrics.jsonl").open("x", buffering=1) as stream:
        def log(row):
            stream.write(json.dumps(row) + "\n")

        log(dict(config=asdict(config) | {"out": str(config.out)},
                 held_out_episodes=sorted(map(int, held_out)), devices=str(jax.devices()),
                 validation_goals=[trial.goal for trial in validation],
                 validation_keys=validation_keys.tolist()))
        neutral = evaluate(params, False)
        initial = evaluate(params, True)
        best = initial["success_rate"]
        save(config.out / "best.msgpack", params)
        save(config.out / "latest.msgpack", params)
        log(dict(round=0, elapsed_seconds=monotonic() - started, best_checkpoint=True,
                 validation=dict(conditioned=initial, neutral=neutral)))

        group_size = config.rollouts_per_goal
        for round_number, episode_ids in enumerate(np.array_split(ids, config.rounds), 1):
            round_start = monotonic()
            counts = np.zeros((2, num_goals, 3), dtype=int)
            exposure = np.zeros((2, num_goals, 5), dtype=int)
            transitions = np.zeros((num_goals, 3), dtype=int)
            segments = []
            feasibility, advantages = [], []
            paused_at_start = sorted(paused)
            excluded = paused if round_number % 3 else ()
            for episode in episode_ids:
                if episode in held_out:
                    continue
                groups = list(branches(int(episode), branch_rng, excluded))
                trials = [branch for branch in groups for _ in range(group_size)]
                if not trials:
                    continue
                results = list(collect(params, trials, keys(rollout_rng, len(trials))))
                status = np.concatenate([result for result, _ in results])
                trace = jax.tree.map(lambda *arrays: np.concatenate(arrays),
                                     *(trace for _, trace in results))
                initial_labels = np.array([branch.feasible for branch in groups])
                final_labels, centered = group_rewards(
                    status.reshape(-1, group_size), trace.lengths.reshape(-1, group_size),
                    initial_labels, collection.SUCCESS, collection.HORIZON)
                labels = np.repeat(final_labels, group_size)
                group_goals = trace.goals[::group_size]
                np.add.at(transitions[:, 0], group_goals, ~initial_labels)
                np.add.at(transitions[:, 1], group_goals, initial_labels)
                np.add.at(transitions[:, 2], group_goals, final_labels & ~initial_labels)
                index = labels.astype(int), trace.goals
                np.add.at(counts, (*index, status), 1)
                np.add.at(exposure[:, :, 0], index, 1)
                np.add.at(exposure[:, :, 1], index, trace.lengths)
                np.add.at(exposure[:, :, 2], index, trace.penalties.sum(axis=1))
                for goal, result in zip(trace.goals[labels], status[labels]):
                    history[goal].append(result == collection.SUCCESS)
                segments.append(trace)
                feasibility.append(labels)
                advantages.append(centered.ravel())

            if segments:
                # Sample across per-episode storage to avoid copying all hidden states a second time.
                ends = np.cumsum([len(trace.goals) for trace in segments])
                for step in range(config.updates):
                    indices = update_rng.integers(ends[-1], size=config.batch_size)
                    locations = np.searchsorted(ends, indices, side="right")
                    offsets = indices - np.r_[0, ends[:-1]][locations]
                    pairs = list(zip(locations, offsets))
                    traces = [jax.tree.map(lambda data: data[i], segments[j]) for j, i in pairs]
                    batch = jax.tree.map(lambda *rows: np.stack(rows), *traces)
                    labels = np.array([feasibility[j][i] for j, i in pairs])
                    centered = np.array([advantages[j][i] for j, i in pairs])
                    params, optimizer_state, metrics = update(
                        params, optimizer_state, (batch, labels, centered))
                    index = labels.astype(int), batch.goals
                    np.add.at(exposure[:, :, 3], index, 1)
                    np.add.at(exposure[:, :, 4], index, batch.lengths)
                    log(dict(round=round_number, update=step + 1,
                             **{name: float(value) for name, value in metrics.items()}))
            del segments, feasibility, advantages

            update_pauses(paused, history)
            report = dict(round=round_number, paused_at_start=paused_at_start,
                          paused_next=sorted(paused), training=describe_outcomes(counts, exposure, transitions))
            if round_number % config.eval_interval == 0 or round_number == config.rounds:
                conditioned = evaluate(params, True)
                report["validation"] = dict(conditioned=conditioned, neutral=neutral)
                if conditioned["success_rate"] > best:
                    best = conditioned["success_rate"]
                    save(config.out / "best.msgpack", params)
                    report["best_checkpoint"] = True
            save(config.out / "latest.msgpack", params)
            seconds = monotonic() - round_start
            report.update(seconds=seconds, elapsed_seconds=monotonic() - started,
                          rollouts_per_second=float(counts.sum() / seconds))
            log(report)
            print(f"Round {round_number}/{config.rounds}, {counts.sum()} trials, "
                  f"{counts[:, :, collection.SUCCESS].sum()} successes, {seconds:.1f}s", flush=True)
    return params


def run_experiment(directory, policy_factory, rounds):
    out = directory / "artifacts"
    if "SLURM_JOB_ID" in os.environ:
        out = Path("/work/ullmann4/embodied-ai-vlm") / directory.name / "runs" / os.environ["SLURM_JOB_ID"]
    print(f"JAX {jax.__version__}, devices {jax.devices()}, output {out}", flush=True)
    run(Config(out, rounds=rounds), policy_factory)
