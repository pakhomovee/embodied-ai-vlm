"""Compare uninterrupted control to fresh five-step queries and independently replayed chunks."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.evaluation.rollouts import make_env
from so101.expert.branches import teacher_chunk
from so101.expert.lift import LiftExpert
from so101.expert.placement import SortExpert, StackExpert

EXPERTS = {"lift": LiftExpert, "stack": StackExpert, "sort": SortExpert}
STRIDE, HORIZON = 5, 30


def scene(task):
    env = make_env(task)
    env.capture_images = False
    return env


def reset(env, seed):
    obs, _ = env.reset(seed=seed)
    return np.concatenate([obs["state"][side + "_arm"] for side in env.arms])


def step(env, command):
    info = env.step(command)[-1]
    applied = np.asarray(info["applied_action"], np.float32)
    if not np.array_equal(command, applied):
        raise AssertionError("Unexpected command change at the drive")
    return applied, info


def run(env, seed, sigma, offset, stride, targets):
    """Start an independent simulation. Never pass controller state across queries."""
    previous = reset(env, seed)
    shocks = np.random.default_rng(seed + offset).standard_normal(
        (env.config.max_steps, len(env.arms), 5)
    )
    trace = []
    while not env.done:
        if env.steps == 0 or (stride and env.steps % stride == 0):
            teacher = EXPERTS[env.task](targets)
        nominal = teacher.act(env, previous)
        phases = teacher.phases if env.task != "lift" else {"right": teacher.phase}
        requested = nominal.copy().reshape(-1, 6)
        requested[:, :5] += sigma * shocks[env.steps]
        command = np.concatenate(
            [
                targets.demonstration(row, prev)
                for row, prev in zip(requested, previous.reshape(-1, 6), strict=True)
            ]
        )
        previous, info = step(env, command)
        trace.append((nominal, previous, phases))
    return trace, info["reason"]


def overlap(env, seed, commands, start, targets):
    """Regenerate both full proposals from separately replayed physical prefixes."""

    def prefix():
        previous = reset(env, seed)
        for command in commands[:start]:
            previous, _ = step(env, command)
        return previous

    # A prefix can include noise. After branching, execute the first five
    # proposed actions exactly, so the second query sees the predicted state.
    first, mask = teacher_chunk(env, EXPERTS[env.task](targets), prefix(), HORIZON)
    if not mask[STRIDE]:
        return 0
    previous = prefix()
    for label in first[:STRIDE]:
        issued = np.concatenate(
            [
                targets.command(row, prev)
                for row, prev in zip(
                    label.reshape(-1, 6), previous.reshape(-1, 6), strict=True
                )
            ]
        )
        previous, _ = step(env, issued)
    second, valid = teacher_chunk(env, EXPERTS[env.task](targets), previous, HORIZON)
    n = HORIZON - STRIDE
    np.testing.assert_array_equal(mask[STRIDE:], valid[:n])
    np.testing.assert_array_equal(first[STRIDE:], second[:n])
    return int(valid[:n].sum())


def check(env, seed, sigma, offset, targets, check_chunks=False):
    ref, outcome = run(env, seed, sigma, offset, 0, targets)
    restarted, reason = run(env, seed, sigma, offset, STRIDE, targets)
    if reason != outcome or len(ref) != len(restarted):
        raise AssertionError(
            (env.task, seed, sigma, outcome, len(ref), reason, len(restarted))
        )
    for t, ((nom, cmd, phase), (new, issued, stage)) in enumerate(
        zip(ref, restarted, strict=True)
    ):
        if (
            not np.array_equal(nom, new)
            or not np.array_equal(cmd, issued)
            or phase != stage
        ):
            raise AssertionError((env.task, seed, sigma, t + 1, phase, stage, nom, new))
    pairs = []
    if check_chunks:
        commands = [r[1] for r in ref]
        for start in range(0, len(ref) - STRIDE, HORIZON):
            shared = overlap(env, seed, commands, start, targets)
            if shared:
                pairs.append([start, shared])
    return {
        "task": env.task,
        "seed": seed,
        "sigma_deg": sigma,
        "reason": reason,
        "uninterrupted_reason": outcome,
        "identical_ticks": len(ref),
        "restarts": (len(ref) - 1) // STRIDE,
        "overlaps": pairs,
    }


def batch(args, task, seeds):
    env = scene(task)
    targets = JointTargets(**compose_run("training").targets)
    try:
        return [
            check(
                env,
                seed,
                sigma,
                args.noise_offset,
                targets,
                seed < args.seed_start + args.chunk_episodes,
            )
            for seed in seeds
            for sigma in args.sigma
        ]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", choices=EXPERTS, nargs="+", default=list(EXPERTS))
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--chunk-episodes", type=int, default=1)
    parser.add_argument("--seed-start", type=int, default=892000)
    parser.add_argument("--noise-offset", type=int, default=13200000)
    parser.add_argument("--sigma", type=float, nargs="+", default=[0.0, 1.0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        min(args.episodes, args.workers) < 1
        or not np.isfinite(args.sigma).all()
        or min(args.chunk_episodes, args.seed_start, args.noise_offset, *args.sigma) < 0
    ):
        parser.error(
            "Expected positive counts, nonnegative seeds and finite nonnegative noise"
        )
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    workers = min(args.workers, args.episodes * len(args.tasks))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = [
            pool.submit(batch, args, task, seeds[i::workers])
            for task in args.tasks
            for i in range(min(workers, args.episodes))
        ]
        rows = [row for job in jobs for row in job.result()]
    rows.sort(key=lambda r: (r["task"], r["sigma_deg"], r["seed"]))
    summary = []
    for task in args.tasks:
        for sigma in args.sigma:
            g = [
                row for row in rows if row["task"] == task and row["sigma_deg"] == sigma
            ]
            result = {
                "task": task,
                "version": EXPERTS[task].version,
                "sigma_deg": sigma,
                "matched_episodes": len(g),
                "uninterrupted_success": sum(
                    r["uninterrupted_reason"] == "success" for r in g
                ),
                "restarted_success": sum(r["reason"] == "success" for r in g),
                "matched_steps": sum(r["identical_ticks"] for r in g),
                "restarts": sum(r["restarts"] for r in g),
                "matching_overlaps": sum(len(r["overlaps"]) for r in g),
                "failed_seeds": [r["seed"] for r in g if r["reason"] != "success"],
            }
            summary.append(result)
            print(result)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "stride": STRIDE,
                "horizon": HORIZON,
                "noise_offset": args.noise_offset,
                "summary": summary,
                "episodes": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
