"""Test the three teachers under constant target bias plus per-command Gaussian noise."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from statistics import median

import numpy as np

from scripts.check_expert_restarts import EXPERTS, STRIDE, reset, scene, step
from so101.actuator.targets import JointTargets
from so101.actuator.trim import JointTrim
from so101.config import compose_run


def disturb(issued, previous, error, targets):
    """Corrupt the final command, then enforce the usual actuator limits."""
    requested = issued.copy().reshape(-1, 6)
    requested[:, :5] += error
    return np.concatenate(
        [
            targets.demonstration(a, p)
            for a, p in zip(requested, previous.reshape(-1, 6), strict=True)
        ]
    )


def phases(teacher, task):
    return {"right": teacher.phase} if task == "lift" else teacher.phases


def rollout(
    env,
    seed,
    bias,
    sigma,
    targets,
    *,
    compensate=True,
    verify=False,
    binary_gripper=False,
):
    previous = reset(env, seed)
    task, arms = env.task, len(env.arms)
    offsets = bias * np.random.default_rng(seed + 24000000).choice(
        [-1, 1], size=(arms, 5)
    )
    noise = np.random.default_rng(seed + 13000000).standard_normal(
        (env.config.max_steps, arms, 5)
    )
    trim = JointTrim(targets, arms) if compensate else None
    reference = (
        EXPERTS[task](targets, binary_gripper=binary_gripper) if verify else None
    )
    trace = {s: [] for s in env.arms}
    errors = []
    while not env.done:
        if env.steps % STRIDE == 0:
            teacher = EXPERTS[task](targets, binary_gripper=binary_gripper)
        nominal = teacher.act(env, previous)
        phase = phases(teacher, task)
        if verify:
            expected = reference.act(env, previous)
            if not np.array_equal(nominal, expected) or phase != phases(
                reference, task
            ):
                raise AssertionError((task, seed, env.steps, nominal, expected))
        for side, name in phase.items():
            if not trace[side] or trace[side][-1][1] != name:
                trace[side].append((env.steps + 1, name))

        issued = trim.command(nominal, previous) if trim else nominal
        applied, info = step(
            env, disturb(issued, previous, offsets + sigma * noise[env.steps], targets)
        )
        if not np.array_equal(nominal[5::6], applied[5::6]):
            raise AssertionError("Unexpected change to gripper target")
        if trim:
            trim.observe(previous, issued, applied)
        errors.append((applied - issued).reshape(-1, 6)[:, :5])
        previous = applied

    row = {
        "task": task,
        "version": teacher.version,
        "max_steps": env.config.max_steps,
        "binary_gripper": binary_gripper,
        "seed": seed,
        "bias_deg": bias,
        "sigma_deg": sigma,
        "offsets_deg": offsets.tolist(),
        "trim_deg": trim.bias.tolist() if trim else None,
        "applied_rmse_deg": float(np.sqrt(np.mean(np.square(errors)))),
        "reason": info["reason"],
        "steps": env.steps,
        "phases": trace,
    }
    if task == "lift":
        row["longest_hold_ticks"] = info["longest_hold_ticks"]
    elif task == "stack":
        row["offset_mm"] = info["center_offset_m"] * 1000
    else:
        row["placed"] = {k: v["placed"] for k, v in info["objects"].items()}
    return row


def batch(task, seeds, args):
    env = scene(task)
    targets = JointTargets(**compose_run("training").targets)
    try:
        return [
            rollout(
                env,
                seed,
                b,
                g,
                targets,
                compensate=not args.no_trim,
                verify=args.verify_restarts,
                binary_gripper=args.binary_gripper,
            )
            for seed in seeds
            for b, g in args.level
        ]
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", choices=EXPERTS, nargs="+", default=list(EXPERTS))
    parser.add_argument(
        "--level",
        nargs=2,
        action="append",
        type=float,
        metavar=("BIAS_DEG", "SIGMA_DEG"),
        required=True,
    )
    parser.add_argument("--seed-start", type=int, default=2200000)
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--no-trim",
        action="store_true",
        help="Run the planner without actuator feedback",
    )
    parser.add_argument(
        "--verify-restarts",
        action="store_true",
        help="Also compare proposals and phases against an uninterrupted planner",
    )
    parser.add_argument(
        "--binary-gripper",
        action="store_true",
        help="Use the shared deployable OPEN/CLOSE decoder",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        min(args.workers, args.episodes) < 1
        or args.seed_start < 0
        or not np.isfinite(args.level).all()
        or np.min(args.level) < 0
    ):
        parser.error(
            "Expected positive counts, nonnegative seeds and finite nonnegative noise"
        )
    if len(set(map(tuple, args.level))) != len(args.level) or len(
        set(args.tasks)
    ) != len(args.tasks):
        parser.error("Duplicate tasks or noise levels")
    seeds = range(args.seed_start, args.seed_start + args.episodes)
    workers = min(args.workers, args.episodes * len(args.tasks))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        jobs = [
            pool.submit(batch, task, seeds[i::workers], args)
            for task in args.tasks
            for i in range(min(workers, args.episodes))
        ]
        rows = [r for job in jobs for r in job.result()]
    rows.sort(key=lambda r: (r["task"], r["bias_deg"], r["sigma_deg"], r["seed"]))
    summary = []
    for task in args.tasks:
        for b, g in args.level:
            group = [
                r
                for r in rows
                if (r["task"], r["bias_deg"], r["sigma_deg"]) == (task, b, g)
            ]
            failed = [r["seed"] for r in group if r["reason"] != "success"]
            summary.append(
                {
                    "task": task,
                    "bias_deg": b,
                    "sigma_deg": g,
                    "success": len(group) - len(failed),
                    "episodes": len(group),
                    "median_steps": median(r["steps"] for r in group),
                    "failed_seeds": failed,
                }
            )
            print(summary[-1])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "stride": STRIDE,
                "trim": not args.no_trim,
                "binary_gripper": args.binary_gripper,
                "verified": args.verify_restarts,
                "summary": summary,
                "episodes": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
