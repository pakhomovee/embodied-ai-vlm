"""Train direct outcome-to-FiLM with rarity-weighted goal sampling."""
from dataclasses import asdict, dataclass
from functools import partial
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ppo-rnn-goal-shared"))

from flax import serialization
import jax
import numpy as np

import collection
from collection_v6 import REASONS, collect_group_trials, diagnostics, select_feasible
from direct_film import GoalPolicy as DirectPolicy
from evaluation_v6 import REFERENCE, freeze, make_evaluator, manifest
from losses_v6 import make_update, components
from policies.film import GoalPolicy as EmbeddedPolicy
from training import Config as SharedConfig, keys, save

@dataclass
class Config(SharedConfig):
    rounds: int = 300
    split_rounds: int = 141
    panel_episodes: int = 500
    rollouts_per_goal: int = 20
    stop_after_successes: int = 3


def atomic_bytes(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def run(config):
    if not (
            1 <= config.stop_after_successes <= config.rollouts_per_goal):
        raise ValueError("The success stop must be between 1 and the trial cap")
    started = monotonic()
    out = config.out
    out.mkdir(parents=True, exist_ok=True)
    rollout = collection.Config(seed=0, base_steps=config.base_steps,
                                trigger_interval=15, radius=7)
    env, expert = collection.load_expert(rollout)
    teacher_hash = hashlib.sha256(serialization.to_bytes(expert.params)).hexdigest()
    count = len(collection.GOALS) + 1
    policy = DirectPolicy(expert, count)
    params = policy.init(jax.random.PRNGKey(config.seed))
    optimizer, update, gradients = make_update(policy, config)
    optimizer_state = optimizer.init(params)
    collect = collection.make_trials(env, policy, collection.HORIZON, diagnostics)
    eligible_total = np.zeros(count, dtype=int)
    eligible_this_round = np.zeros(count, dtype=int)
    selector = partial(select_feasible, total=eligible_total, round_counts=eligible_this_round)
    source = collection.branch_source(rollout, env, expert, selector, metadata=True)
    validation_rng, *rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(0).spawn(4)]
    if config.seed:
        rngs = [np.random.default_rng(s) for s in np.random.SeedSequence(config.seed).spawn(4)[1:]]
    branch_rng, rollout_rng, update_rng = rngs
    ids, held, panels = freeze(config, rollout, env, expert, validation_rng)
    reference_policy = EmbeddedPolicy(expert, count)
    reference_params = reference_policy.init(jax.random.PRNGKey(0))
    probe = jax.numpy.stack([row[0].hidden for row in panels["validation"][0]])
    probe_goals = jax.numpy.array([row[0].goal for row in panels["validation"][0]])
    np.testing.assert_array_equal(policy.logits_from_hidden(params, probe, probe_goals),
                                  reference_policy.logits_from_hidden(reference_params, probe, probe_goals))
    evaluate = make_evaluator(env, policy, out)
    resolved = asdict(config) | {"out": str(out),
                                 "teacher_sha256": teacher_hash, "teacher_seed": 0}
    state_path = out / "resume.msgpack"
    metrics_path = out / "metrics.jsonl"
    frozen = manifest(panels)
    elapsed_before_resume = 0

    with metrics_path.open("a+b") as stream:
        def log(row):
            stream.write((json.dumps(row, allow_nan=False) + "\n").encode())
            stream.flush()

        def checkpoint(number):
            state_bytes = serialization.msgpack_serialize(dict(
                params=serialization.to_state_dict(params),
                best_params=serialization.to_state_dict(best_params),
                optimizer=serialization.to_state_dict(optimizer_state),
                metadata=json.dumps(dict(
                    round=number, best=best, eligible_total=eligible_total.tolist(),
                    rng=[rng.bit_generator.state for rng in rngs],
                    offset=stream.tell(), neutral=neutral, config=resolved,
                    elapsed_seconds=elapsed_before_resume + monotonic() - started,
                    manifest_sha256=manifest_hash))))
            atomic_bytes(out / f"checkpoint-{number:03}.msgpack", state_bytes)
            atomic_bytes(state_path, state_bytes)
            save(out / "latest.msgpack", params)
            save(out / "best.msgpack", best_params)

        manifest_data = json.dumps(frozen, sort_keys=True).encode()
        manifest_hash = hashlib.sha256(manifest_data).hexdigest()
        if state_path.exists():
            state = serialization.msgpack_restore(state_path.read_bytes())
            meta = json.loads(state["metadata"])
            previous_config = dict(meta["config"])
            previous_rounds = previous_config.pop("rounds")
            current_config = {key: value for key, value in resolved.items() if key != "rounds"}
            if (previous_config != current_config or previous_rounds > config.rounds
                    or meta["manifest_sha256"] != manifest_hash):
                raise RuntimeError("Resume configuration or evaluation manifest changed")
            if previous_rounds < config.rounds:
                atomic_bytes(out / f"checkpoint-{meta['round']:03}.msgpack", state_path.read_bytes())
            params = serialization.from_state_dict(params, state["params"])
            best_params = serialization.from_state_dict(params, state["best_params"])
            optimizer_state = serialization.from_state_dict(optimizer_state, state["optimizer"])
            first, best, neutral = meta["round"] + 1, meta["best"], meta["neutral"]
            elapsed_before_resume = meta["elapsed_seconds"]
            eligible_total[:] = meta["eligible_total"]
            for rng, state_rng in zip(rngs, meta["rng"]):
                rng.bit_generator.state = state_rng
            stream.truncate(meta["offset"])
            stream.seek(0, os.SEEK_END)
            save(out / "latest.msgpack", params)
            save(out / "best.msgpack", best_params)
        else:
            stream.truncate(0)
            stream.seek(0)
            atomic_bytes(out / "validation_manifest.json", manifest_data)
            try:
                commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE, text=True,
                                                 stderr=subprocess.DEVNULL).strip()
            except subprocess.CalledProcessError:
                commit = "unversioned snapshot"
            log(dict(config=resolved, commit=commit, devices=str(jax.devices()), backend=jax.default_backend(),
                     packages={name: version(name) for name in
                               ("jax", "jaxlib", "flax", "optax", "numpy", "craftax", "distrax", "orbax-checkpoint")},
                     held_out_episodes=sorted(map(int, held)),
                     validation_goals=[row["goal"] for row in frozen["validation"]],
                     validation_keys=[row["key"] for row in frozen["validation"]]))
            evaluation_start = monotonic()
            neutral = evaluate(params, panels["validation"], "validation-000", "neutral")
            initial = evaluate(params, panels["validation"], "validation-000", "requested")
            if initial["successes"] != neutral["successes"]:
                raise RuntimeError("Initial conditioned and neutral validation diverged")
            expected_neutral = json.loads(REFERENCE.read_text())["neutral_successes"]
            if (config.split_rounds == 141 and config.eval_trials == 200
                    and neutral["successes"] != expected_neutral):
                print(f"Reference validation mismatch on {jax.default_backend()}: "
                      f"{neutral['successes']}/200 vs {expected_neutral}/200", flush=True)
                if jax.default_backend() == "gpu":
                    raise RuntimeError("Investigate the v4 neutral reproduction before training")
            first, best, best_params = 1, initial["success_rate"], params
            log(dict(round=0, best_checkpoint=True, evaluation_seconds=monotonic() - evaluation_start,
                     setup_seconds=evaluation_start - started,
                     validation=dict(conditioned=initial, neutral=neutral)))
            checkpoint(0)

        size = config.rollouts_per_goal
        schedule = np.array_split(ids, config.split_rounds)
        for number in range(config.split_rounds, config.rounds):
            start = number * config.episodes_per_round
            schedule.append(np.arange(start, start + config.episodes_per_round))
        for number in range(first, config.rounds + 1):
            round_start = monotonic()
            eligible_this_round.fill(0)
            counts = np.zeros((count, 3), dtype=int)
            exposure = np.zeros((count, 5), dtype=int)
            selected = np.zeros((count, 3), dtype=int)
            statistics = np.zeros((count, 10 + len(REASONS)), dtype=int)
            segments, advantages, eligible_groups = [], [], []
            for episode in schedule[number - 1]:
                if episode in held:
                    continue
                groups = list(source(episode, branch_rng))
                if not groups:
                    continue
                branches = [row[0] for row in groups]
                trial_keys = keys(rollout_rng, len(groups) * size)
                group_ids, status, (trace, details) = collect_group_trials(
                    collect, params, branches, trial_keys.reshape(len(groups), size, 2),
                    config.stop_after_successes)
                reached = status == collection.SUCCESS
                attempts = np.bincount(group_ids, minlength=len(groups))
                successes = np.bincount(group_ids, weights=reached, minlength=len(groups))
                reward = np.where(reached, 1 + 0.10 * (collection.HORIZON - trace.lengths)
                                  / (collection.HORIZON - 1), 0)
                average = np.bincount(group_ids, weights=reward) / attempts
                centered = (reward - average[group_ids]).astype(np.float32)
                low, high = np.full(len(groups), np.inf), np.full(len(groups), -np.inf)
                np.minimum.at(low, group_ids, reward)
                np.maximum.at(high, group_ids, reward)
                zero_advantage = low == high
                centered[zero_advantage[group_ids]] = 0
                group_goals = np.array([branch.goal for branch in branches])
                for column, values in enumerate((1, successes >= config.stop_after_successes,
                                                  attempts == size)):
                    np.add.at(selected[:, column], group_goals, values)
                np.add.at(statistics[:, 0], group_goals, successes == 0)
                np.add.at(statistics[:, 1], group_goals, zero_advantage)
                np.add.at(statistics, (group_goals, [row[3] + 1 for row in groups]), 1)
                reasons = details[0]
                revised = reasons != 0
                for column, values in enumerate((
                        np.where(status == collection.SUCCESS, trace.lengths, 0),
                        trace.penalties.sum(axis=1), revised.sum(axis=1), details[1].sum(axis=1),
                        *(((reasons & bit) != 0).sum(axis=1) for bit in REASONS.values())), 6):
                    np.add.at(statistics[:, column], trace.goals, values)
                trace = trace._replace(penalties=revised)
                np.add.at(counts, (trace.goals, status), 1)
                for column, values in enumerate((1, trace.lengths, trace.penalties.sum(axis=1))):
                    np.add.at(exposure[:, column], trace.goals, values)
                segment_index = len(segments)
                segments.append(trace)
                advantages.append(centered.ravel())
                for group in np.flatnonzero(successes > 0):
                    eligible_groups.append((segment_index, np.flatnonzero(group_ids == group)))

            collection_seconds = monotonic() - round_start
            updates_start = monotonic()
            diagnostics_seconds = 0.
            applied_updates = 0
            fixed_ppo = None
            if segments:
                batch_size = max(config.batch_size, config.rollouts_per_goal)
                ends = np.cumsum([len(trace.goals) for trace in segments])
                starts = np.r_[0, ends[:-1]]
                def make_batch(indices, weights):
                    valid_count = len(indices)
                    indices = np.pad(indices, (0, batch_size - valid_count), constant_values=indices[0])
                    locations = np.searchsorted(ends, indices, side="right")
                    offsets = indices - starts[locations]
                    pairs = list(zip(locations, offsets))
                    rows = [jax.tree.map(lambda data: data[i], segments[j]) for j, i in pairs]
                    batch = jax.tree.map(lambda *rows: np.stack(rows), *rows)
                    centered = np.array([advantages[j][i] for j, i in pairs])
                    valid = np.arange(batch_size) < valid_count
                    return batch, centered, valid, np.asarray(weights, dtype=np.float32)

                # Pack whole successful branch-goal groups into fixed-size minibatches.
                groups = [starts[j] + ids for j, ids in eligible_groups]
                update_rng.shuffle(groups)
                ppo_batches, current = [], []
                for group in groups:
                    if len(group) > batch_size:
                        raise ValueError("A branch group exceeds the minibatch size")
                    if len(current) + len(group) > batch_size:
                        ppo_batches.append(np.asarray(current, dtype=int))
                        current = []
                    current.extend(group.tolist())
                if current:
                    ppo_batches.append(np.asarray(current, dtype=int))
                all_indices = update_rng.permutation(ends[-1])
                batch_count = max(len(ppo_batches), (len(all_indices) + batch_size - 1) // batch_size)
                regularizer_batches = np.array_split(all_indices, batch_count)
                if ppo_batches:
                    fixed_ppo = make_batch(ppo_batches[0], [1, 0, 0])
                    fixed_before = float(components(policy, params, *fixed_ppo)[1]["ppo"])
                all_advantages = np.concatenate(advantages)
                log(dict(round=number, advantage_mean=float(all_advantages.mean()),
                         advantage_std=float(all_advantages.std()),
                         advantage_nonzero_fraction=float(np.mean(all_advantages != 0)),
                         ppo_trajectories=sum(map(len, ppo_batches)),
                         regularizer_trajectories=int(ends[-1])))
                # Pair each regularizer minibatch with a PPO minibatch where available.
                empty_ppo = make_batch(np.array([0]), [0, 0, 0])
                for i, indices in enumerate(regularizer_batches):
                    ppo_args = make_batch(ppo_batches[i], [1, 0, 0]) if i < len(ppo_batches) else empty_ppo
                    reg_args = make_batch(indices, [0, 1, 1])
                    arguments = (ppo_args, reg_args)
                    applied_updates += 1
                    metrics_extra = {}
                    if applied_updates % 100 == 0:
                        diagnostic_start = monotonic()
                        norms, cosine = map(np.asarray, gradients(params, arguments))
                        metrics_extra = dict(gradient_norms=norms.tolist(),
                                             task_cosines=[float(x) if np.isfinite(x) else None for x in cosine])
                        diagnostics_seconds += monotonic() - diagnostic_start
                    params, optimizer_state, metrics = update(params, optimizer_state, arguments)
                    metrics = {name: float(value) for name, value in metrics.items()}
                    batch, _, valid, _ = reg_args
                    np.add.at(exposure[:, 3], batch.goals[valid], 1)
                    np.add.at(exposure[:, 4], batch.goals[valid], batch.lengths[valid])
                    log(dict(round=number, update=applied_updates, **metrics, **metrics_extra))
                if fixed_ppo is not None:
                    fixed_after = float(components(policy, params, *fixed_ppo)[1]["ppo"])
                    log(dict(round=number, fixed_ppo_before=fixed_before, fixed_ppo_after=fixed_after))
            updates_seconds = monotonic() - updates_start
            outcomes = {}
            fields = ("all_failure_groups", "zero_advantage_groups", "neither", "static_only",
                      "demonstrated_only", "both", "successful_step_sum", "old_flags", "revised_flags", "damage",
                      *REASONS)
            for goal, definition in enumerate(collection.GOALS, 1):
                diagnostic = dict(zip(fields, map(int, statistics[goal])))
                groups, reached_target, capped = map(int, selected[goal])
                succeeds, failures, timeouts = map(int, counts[goal])
                attempts, steps, penalties, sampled, sampled_steps = map(int, exposure[goal])
                outcome = outcomes[definition.id] = dict(
                    eligible_branches=int(eligible_this_round[goal]), groups_sampled=groups,
                    attempts=attempts, successes=succeeds,
                    unsuccessful_trials=failures + timeouts,
                    success_rate=succeeds / attempts if attempts else None,
                    groups_reaching_three_successes=reached_target, groups_at_trial_cap=capped,
                    active_steps=steps, flagged_steps=penalties,
                    optimizer_samples=sampled, optimizer_sampled_steps=sampled_steps,
                )
                diagnostic.update(
                    all_failure_fraction=diagnostic["all_failure_groups"] / groups if groups else None,
                    zero_advantage_fraction=diagnostic["zero_advantage_groups"] / groups if groups else None,
                    mean_success_step=diagnostic["successful_step_sum"] / succeeds if succeeds else None,
                )
                outcome["diagnostics"] = diagnostic
            report = dict(round=number, training=outcomes, collection_seconds=collection_seconds,
                          updates_seconds=updates_seconds, diagnostics_seconds=diagnostics_seconds,
                          active_steps=int(exposure[:, 1].sum()),
                          applied_updates=applied_updates)
            if number % config.eval_interval == 0 or number == config.rounds:
                evaluation_start = monotonic()
                conditioned = evaluate(params, panels["validation"], f"validation-{number:03}", "requested")
                report.update(validation=dict(conditioned=conditioned, neutral=neutral),
                              evaluation_seconds=monotonic() - evaluation_start)
                if conditioned["success_rate"] > best:
                    best, best_params = conditioned["success_rate"], params
                    save(out / "best.msgpack", best_params)
                    report["best_checkpoint"] = True
            seconds = monotonic() - round_start
            log(dict(report, seconds=seconds,
                     elapsed_seconds=elapsed_before_resume + monotonic() - started,
                     rollouts_per_second=float(counts.sum() / seconds)))
            if number % 20 == 0 or number == config.rounds:
                checkpoint(number)
            print(f"Round {number}/{config.rounds}, {counts.sum()} trials, {seconds:.1f}s", flush=True)

        final_start = monotonic()
        final = {panel: {mode: evaluate(params, panels[panel], panel, mode)
                         for mode in modes}
                 for panel, modes in (("panel", ("requested", "neutral", "permuted")),
                                      ("fallback", ("requested", "neutral")))}
        log(dict(final_evaluation=final, evaluation_seconds=monotonic() - final_start,
                 elapsed_seconds=elapsed_before_resume + monotonic() - started))
    return params


if __name__ == "__main__":
    job = os.getenv("SLURM_JOB_ID")
    if job:
        out = Path("/work/ullmann4/embodied-ai-vlm") / HERE.name / "runs" / "1996996"
    else:
        out = HERE / "artifacts"
    print(f"Output {out}", flush=True)
    run(Config(out))
