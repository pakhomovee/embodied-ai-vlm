"""Collect student decisions and keep task-balanced, independently replayed corrections."""

import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.evaluation.rollouts import make_env
from so101.expert.branches import EXPERTS, arm_phases, branch_state, label_episode
from so101.expert.sampling import (
    ARMS,
    CANDIDATE_BUDGET,
    SAMPLER_VERSION,
    STRIDE,
    choose,
    recovery_signals,
    shortlist,
    validate_budget,
)
from so101.policy.observation import ObservationHistory
from so101.trainer.runtime import write_json

HORIZON = 30
TARGET_CFG = OmegaConf.to_container(compose_run("training").targets, resolve=True)


def rollout(env, policy, seed, *, binary_gripper=False):
    """Run the student alone. The expert only annotates states visited by the student."""
    import torch

    if tuple(env.arms) != ARMS[env.task]:
        raise ValueError("Unexpected simulator arm order")
    if getattr(policy, "task", env.task) != env.task:
        raise ValueError("Student and simulator tasks disagree")
    if hasattr(policy, "reset"):
        policy.reset()
    env.capture_images = True
    obs, _ = env.reset(seed=seed)
    targets = JointTargets(**TARGET_CFG)
    history = ObservationHistory(targets, (192, 144), arms=env.arms)
    teacher = EXPERTS[env.task](targets, binary_gripper=binary_gripper)
    phases, items, states, steps, commands, refs = [], [], [], [], [], []
    while not env.done:
        item = history.encode(obs)
        items.append(item)
        steps.append(env.steps)
        states.append(branch_state(env))
        batch = {
            k: torch.as_tensor(v, device=policy.device)[None] for k, v in item.items()
        }
        with torch.inference_mode():
            plan = policy.predict_chunk(batch)[0, :STRIDE].cpu().numpy()
        if plan.shape not in ((STRIDE, 6 * len(env.arms)), (STRIDE, len(env.arms), 6)):
            raise ValueError("Expected five normalized commands in simulator arm order")
        for i, action in enumerate(plan):
            ref = teacher.act(env, history.previous_target)
            phases.append(arm_phases(teacher, env.arms))
            if i == 0:
                refs.append(ref)
            cmd = history.command(action)
            env.capture_images = i == STRIDE - 1
            obs, _, _, _, info = env.step(cmd)
            if not np.array_equal(cmd, info["applied_action"]):
                raise RuntimeError("Student target changed at the simulator drive")
            commands.append(cmd)
            if env.done:
                break
    return dict(
        task=env.task,
        seed=seed,
        binary_gripper=binary_gripper,
        commands=np.stack(commands),
        steps=np.asarray(steps),
        states=np.stack(states),
        refs=np.stack(refs),
        student_phases=np.asarray(phases),
        reason=info["reason"],
        **{key: np.stack([item[key] for item in items]) for key in ("rgb", "joints")},
    )


def _prepare_replay(data, candidate_budget):
    """Discard unneeded RGB histories before crossing the process boundary."""
    ids = shortlist(
        data["student_phases"], int(data["seed"]), data["task"], candidate_budget
    )
    return dict(
        data,
        candidate_ids=ids,
        candidate_budget=candidate_budget,
        rgb=data["rgb"][ids],
        joints=data["joints"][ids],
    )


def sample_episode(data, *, overrides=(), candidate_budget=CANDIDATE_BUDGET):
    """Select whole chunks using only the part that a replan would execute."""
    task, seed = data["task"], int(data["seed"])
    arms = ARMS[task]
    steps, commands = data["steps"], data["commands"]
    student, refs = data["student_phases"], data["refs"]
    if len(student) != len(commands) or not np.array_equal(
        steps, np.arange(0, len(commands), STRIDE)
    ):
        raise ValueError("Expected every student decision and command")
    if "candidate_ids" not in data:
        data = _prepare_replay(data, candidate_budget)
    candidates, candidate_budget = data["candidate_ids"], data["candidate_budget"]
    actions, mask, phases, intents = label_episode(
        seed,
        commands,
        steps,
        data["states"],
        HORIZON,
        TARGET_CFG,
        overrides,
        task=task,
        trace=True,
        candidates=candidates if candidate_budget is not None else None,
        binary_gripper=data["binary_gripper"],
    )
    targets = JointTargets(**TARGET_CFG)
    expected = np.stack([targets.label(row) for row in refs.reshape(-1, 6)]).reshape(
        refs.shape
    )
    if not np.array_equal(actions[:, 0], expected[candidates]) or not np.array_equal(
        phases[:, 0], student[steps[candidates]]
    ):
        raise RuntimeError(
            f"Teacher replay disagrees with live annotations at seed {seed}"
        )
    # Keep the full time axis for temporal bins and live recovery timing.
    # Empty entries are unknown. Only real teacher futures may qualify.
    replayed = np.zeros(len(steps), bool)
    replayed[candidates] = True
    windows = np.full((len(steps), STRIDE, len(arms)), "", dtype=phases.dtype)
    windows[candidates] = phases[:, :STRIDE]
    tags = recovery_signals(student, windows)
    ids = choose(
        windows,
        np.random.default_rng(seed),
        task=task,
        recovery=tags,
        available=replayed,
    )
    rows = np.searchsorted(candidates, ids)
    # Retain the old one-dimensional first-phase fields for single-arm readers.
    first = student[steps]
    if len(arms) == 1:
        first = first[:, 0]
    return {
        "task": task,
        "seed": seed,
        "arms": arms,
        "sampler_version": SAMPLER_VERSION,
        "candidate_budget": candidate_budget or 0,
        "replayed": replayed,
        "expert_version": EXPERTS[task].version,
        "binary_gripper": data["binary_gripper"],
        "reason": data["reason"],
        "commands": commands,
        "student_phases": student,
        "errors": commands[steps] - refs,
        "all_phases": first,
        "all_phase_windows": windows,
        "all_recovery": tags,
        "steps": steps[ids],
        "rgb": data["rgb"][rows],
        "joints": data["joints"][rows],
        "actions": actions[rows],
        "mask": mask[rows],
        "phases": first[ids],
        "chunk_phases": phases[rows],
        "close_intents": intents[rows],
        "recovery": tags[ids],
    }


def label_and_save(path, data, *, overrides=(), candidate_budget=CANDIDATE_BUDGET):
    samples = sample_episode(
        data, overrides=overrides, candidate_budget=candidate_budget
    )
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **samples)
    tmp.replace(path)


def coverage(files):
    """Count decisions once per phase per arm, including entries inside a chunk."""
    counts = {}
    for path in files:
        with np.load(path) as f:
            indices = f["steps"] // STRIDE
            windows, tags = f["all_phase_windows"], f["all_recovery"]
            for a, side in enumerate(f["arms"].tolist()):
                table = counts.setdefault(side, {})
                for group, values in (
                    ("phase", windows[:, :, a]),
                    ("recovery", tags[:, a, None]),
                ):
                    rows = table.setdefault(group, {})
                    for label in sorted(set(values.flat) - {""}):
                        present = (values == label).any(axis=1)
                        row = rows.setdefault(str(label), Counter())
                        row["available"] += int(present.sum())
                        row["selected"] += int(present[indices].sum())
                        if group == "phase":
                            inside = present & (values[:, 0] != label)
                            row["inside_only"] += int(inside.sum())
                            row["selected_inside_only"] += int(inside[indices].sum())
    return counts


def gather_policy(
    policy,
    folder,
    seeds,
    workers,
    *,
    task,
    binary_gripper=False,
    candidate_budget=CANDIDATE_BUDGET,
):
    """Use a compatible student for the given task. Only the parent runs inference."""
    validate_budget(candidate_budget)
    if task not in ARMS:
        raise ValueError(f"Unknown sampling task {task}")
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    seeds = list(seeds)
    if len(set(seeds)) != len(seeds):
        raise ValueError("Use unique episode seeds to avoid duplicate writes")
    files = [folder / f"{seed}.npz" for seed in seeds]
    todo = []
    for seed, path in zip(seeds, files):
        if not path.exists():
            todo.append((seed, path))
            continue
        expected = {
            "seed": seed,
            "task": task,
            "sampler_version": SAMPLER_VERSION,
            "candidate_budget": candidate_budget or 0,
            "expert_version": EXPERTS[task].version,
            "binary_gripper": binary_gripper,
        }
        with np.load(path) as f:
            if any(k not in f or f[k].item() != v for k, v in expected.items()):
                raise ValueError(
                    f"Incompatible DAgger sample {path}. Use a fresh folder."
                )
    if todo:
        env = make_env(task)
        try:
            with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
                jobs = set()
                for j, (seed, path) in enumerate(todo, 1):
                    data = rollout(env, policy, seed, binary_gripper=binary_gripper)
                    payload = _prepare_replay(data, candidate_budget)
                    del data
                    jobs.add(pool.submit(label_and_save, path, payload))
                    if len(jobs) >= workers * 2:
                        finished, jobs = wait(jobs, return_when=FIRST_COMPLETED)
                        for job in finished:
                            job.result()
                    if j % 10 == 0 or j == len(todo):
                        print(
                            folder,
                            j,
                            len(todo),
                            seed,
                            payload["reason"],
                            time.ctime(),
                            flush=True,
                        )
                for job in jobs:
                    job.result()
        finally:
            env.close()
    write_json(folder / "coverage.json", coverage(files))
    return files
