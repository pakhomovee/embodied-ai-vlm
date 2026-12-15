"""Paired evaluation of Stack and Sort, with arm noise applied after the expert acts."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, median

import numpy as np

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.expert.placement import PHASES, SortExpert, StackExpert
from so101.simulator.sort_env import SortEnv
from so101.simulator.stack_env import StackEnv

TASKS = {"stack": (StackEnv, StackExpert), "sort": (SortEnv, SortExpert)}


def rollout(env, expert, seed, sigma, noise_offset, limits):
    obs, _ = env.reset(seed=seed)
    previous = np.concatenate([obs["state"][side + "_arm"] for side in env.arms])
    expert.reset()
    # Draw the same shocks in paired trials regardless of their termination time.
    rng = np.random.default_rng(seed + noise_offset)
    shocks = rng.standard_normal((env.config.max_steps, len(env.arms), 5))
    traces = {side: [] for side in env.arms}
    rollbacks, errors = [], []
    while not env.done:
        nominal = expert.act(env, previous).reshape(len(env.arms), 6)
        requested = nominal.copy()
        requested[:, :5] += sigma * shocks[env.steps]
        applied = np.stack(
            [
                limits.demonstration(a, b)
                for a, b in zip(requested, previous.reshape(-1, 6), strict=True)
            ]
        )
        _, _, _, _, info = env.step(applied.ravel())
        previous = np.asarray(info["applied_action"], np.float32)
        if not np.array_equal(previous, applied.ravel()) or not np.array_equal(
            applied[:, 5], nominal[:, 5]
        ):
            raise RuntimeError("Unexpected change to a noisy command or gripper target")
        errors.append(applied[:, :5] - nominal[:, :5])
        for side, phase in expert.phases.items():
            trace = traces[side]
            if not trace or trace[-1][1] != phase:
                if trace and PHASES.index(phase) < PHASES.index(trace[-1][1]):
                    rollbacks.append([env.steps, side, trace[-1][1], phase])
                trace.append([env.steps, phase])
    row = {
        "task": env.task,
        "seed": seed,
        "sigma_deg": sigma,
        "steps": env.steps,
        "reason": info["reason"],
        "clean_success": info["reason"] == "success" and not rollbacks,
        "phases": traces,
        "rollbacks": rollbacks,
        "stable_ticks": info["stable_ticks"],
        "required_ticks": env.required_ticks,
        "applied_rmse_deg": float(np.sqrt(np.mean(np.square(errors)))),
    }
    if env.task == "stack":
        row.update(
            offset_mm=1000 * info["center_offset_m"],
            supported=info["red_supported_by_green"],
            grasped_red=info["had_red_grasp"],
            released=info["released"],
        )
    else:
        row.update(
            carried=info["carried"],
            both_carried=info["both_carried"],
            placed={role: bool(obj["placed"]) for role, obj in info["objects"].items()},
        )
    return row


def batch(args, seeds):
    rows = []
    for task in args.tasks:
        env_class, expert_class = TASKS[task]
        env, expert = env_class(), expert_class()
        env.capture_images = False
        limits = JointTargets(**compose_run("training").targets)
        try:
            for seed in seeds:
                for sigma in args.sigma:
                    rows.append(
                        rollout(env, expert, seed, sigma, args.noise_offset, limits)
                    )
        finally:
            env.close()
    return rows


def summarize(rows):
    for task, sigma in sorted({(r["task"], r["sigma_deg"]) for r in rows}):
        group = [r for r in rows if (r["task"], r["sigma_deg"]) == (task, sigma)]
        good = [r for r in group if r["reason"] == "success"]
        yield {
            "task": task,
            "version": TASKS[task][1].version,
            "sigma_deg": sigma,
            "total": len(group),
            "success": len(good),
            "clean_success": sum(r["clean_success"] for r in group),
            "episodes_with_rollback": sum(bool(r["rollbacks"]) for r in group),
            "median_success_steps": median(r["steps"] for r in good) if good else None,
            "mean_applied_rmse_deg": mean(r["applied_rmse_deg"] for r in group),
            "failed_seeds": [r["seed"] for r in group if r["reason"] != "success"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--sigma", nargs="+", type=float, default=[0.0, 1.0])
    parser.add_argument("--seed-start", type=int, default=880000)
    parser.add_argument("--noise-offset", type=int, default=7350000)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        min(args.workers, args.episodes) < 1
        or min(args.seed_start, args.noise_offset, *args.sigma) < 0
        or not np.isfinite(args.sigma).all()
    ):
        parser.error(
            "Expected positive counts, nonnegative seeds and finite nonnegative noise"
        )
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    n = min(args.workers, args.episodes)
    with ProcessPoolExecutor(n, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(batch, args, seeds[i::n]) for i in range(n)]
        rows = sorted(
            (r for j in jobs for r in j.result()),
            key=lambda r: (r["task"], r["sigma_deg"], r["seed"]),
        )
    summary = list(summarize(rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"noise_offset": args.noise_offset, "summary": summary, "episodes": rows},
            indent=2,
        )
        + "\n"
    )
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
