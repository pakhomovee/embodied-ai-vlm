"""Spawn-safe rollout and replay workers. Only the inference coordinator needs torch."""

import json
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from multiprocessing import get_context
from multiprocessing.connection import wait as ready

import cv2
import numpy as np
import sapien

from so101.actuator.gripper import BinaryGripper
from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.data import domain
from so101.data.expert_bc import (
    SIZE,
    CameraLabels,
    feasible_command,
    initial_command,
    mount,
    report,
)
from so101.data.multitask_windows import TASKS, make_windows, save_windows
from so101.expert.branches import (
    EXPERTS,
    _check_boundary,
    _replay_angles,
    _replay_physics,
    _score_snapshot,
    arm_phases,
    branch_state,
)
from so101.expert.sampling import (
    SAMPLER_VERSION,
    STRIDE,
    choose,
    recovery_signals,
    shortlist,
)
from so101.trainer.fast_env import setup

VERSION = 8
SLOT = (3, 144, 192, 3)


@lru_cache
def _targets():
    return JointTargets(**compose_run("training").targets)


def _capture(world, cameras, small):
    images = world.capture(cameras)
    if small:
        return np.stack(list(images.values()))
    return np.stack(
        [cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA) for im in images.values()]
    )


def episode(job, query, *, diagnostics=False):
    task, seed, path, small, limit, budget, *profiles = job
    profile = profiles[0] if profiles else "sim2real"
    env, a, b, offsets = setup(
        task, seed, small=small, limit=limit, training=path is not None, profile=profile
    )
    targets = _targets()
    expert = EXPERTS[task](targets, binary_gripper=True)
    gripper = BinaryGripper()
    obs, reset = env.reset(seed=seed)
    cameras = mount(env.world, offsets)
    train = path is not None
    tracker = None
    if diagnostics and not train:
        from so101.evaluation.milestones import Milestones
        tracker = Milestones(task)
    projection = CameraLabels(env, cameras) if train else None
    previous = np.stack(list(obs["state"].values()))
    if profile != "legacy":
        previous = initial_command(previous, targets, a, b)
    u = report(previous, a, b)
    bits = np.zeros(len(env.arms), bool)
    rows, frames, states, phases, commands, refs = [], [], [], [], [], []
    started = time.monotonic()
    while not env.done:
        measured = np.stack(list(obs["state"].values()))
        feedback = report(measured, a, b)
        feedback[:, :5] += domain.sensor_noise(env.domain, env.steps, a.shape)
        state = np.column_stack((feedback, bits))
        frame = domain.corrupt(_capture(env.world, cameras, small), env.domain["cameras"], seed, env.steps)
        if train:
            frames.append(frame)
            states.append(state)
            centers = np.stack([env.cubes[r].pose.p for r in env.roles])
            xy, _, vis, _ = projection.read(centers)
            grasp = [
                [env.grasp(env.contacts(env.cubes[r]), s)[1] for r in env.roles]
                for s in env.arms
            ]
            rows.append((branch_state(env), _score_snapshot(env), xy, vis, grasp))
        plan = query(task, env.steps, frame, state)
        for k, pred in enumerate(plan):
            if train:
                ref = expert.act(env, previous.ravel()).reshape(-1, 6)
                phases.append(arm_phases(expert, env.arms))
                if k == 0:
                    refs.append(feasible_command(ref, previous, targets, a, b))
            bits = pred[:, 5] > 0
            goal = np.clip(
                pred[:, :5], u[:, :5] - targets.slew[:5], u[:, :5] + targets.slew[:5]
            )
            u[:, :5] = np.clip(goal, targets.lower[:5], targets.upper[:5])
            physical = u.copy()
            physical[:, :5] = a * u[:, :5] + b
            for j in range(len(bits)):
                physical[j, 5] = gripper.target(
                    previous[j, 5], measured[j, 5], close=bits[j], step=env.steps
                )
            obs, _, _, _, info = env.step(physical.ravel(), observe_tick=tracker)
            previous = np.asarray(info["applied_action"], np.float32).reshape(-1, 6)
            measured = np.stack(list(obs["state"].values()))
            if train:
                commands.append(previous.ravel())
            if env.done:
                break
    result = {
        "task": task,
        "seed": seed,
        "reason": info["reason"],
        "steps": env.steps,
        "seconds": time.monotonic() - started,
        "domain": domain.manifest(env.config, env.domain, a, b, offsets),
        "spawn": reset["spawn"],
    }
    if tracker is not None:
        result["milestones"] = tracker.summary(env, info)
    env.close()
    if not train:
        return result, None
    student = np.asarray(phases)
    candidates = shortlist(student, seed, task, budget)
    # Coalesce overlapping histories before disk or interprocess transfer.
    frame_ids, history = np.unique(
        np.maximum(0, candidates[:, None] - np.arange(3, -1, -1)), return_inverse=True
    )
    with path.with_suffix(".pending").open("wb") as f:
        for i in frame_ids:
            frames[i].tofile(f)
    payload = (
        job,
        student,
        candidates,
        history.reshape(-1, 4),
        np.stack(states)[frame_ids],
        np.stack(commands),
        [rows[i] for i in candidates],
        np.stack(refs)[candidates],
        result,
    )
    return result, payload


def _teacher(env, expert, previous, a, b, actions, close, phases, mask):
    expert.reset(resume_motion=True)
    for k in range(len(mask)):
        goal = expert.act(env, previous.ravel()).reshape(-1, 6)
        q = feasible_command(goal, previous, expert.targets, a, b)
        if not k:
            first = q.copy()
        phases[k] = arm_phases(expert, env.arms)
        close[k] = [expert.close_intents[s] for s in env.arms]
        actions[k] = report(q, a, b)[:, :5]
        mask[k] = True
        info = env.step(q.ravel())[-1]
        if not np.array_equal(q.ravel(), info["applied_action"]):
            raise RuntimeError("Clipped teacher action")
        previous = q
        if env.done:
            break
    return first


def replay(payload):
    start = time.monotonic()
    job, student, ids, history, states, cmd, rows, refs, result = payload
    task, seed, path, small, limit, budget, *profiles = job
    profile = profiles[0] if profiles else "sim2real"
    env, a, b, offsets = setup(task, seed, physics=True, limit=limit, profile=profile)
    if domain.manifest(env.config, env.domain, a, b, offsets) != result["domain"]:
        raise RuntimeError(f"Replay settings changed at {seed}")
    arms = len(env.arms)
    expert = EXPERTS[task](_targets(), binary_gripper=True)
    n = len(ids)
    mask = np.zeros((n, 30), bool)
    phases = np.full((n, 30, arms), "", dtype="U12")
    actions = np.zeros((n, 30, arms, 5), np.float32)
    close = np.zeros_like(phases, dtype=bool)
    try:
        for i, idx in enumerate(ids):
            step = idx * STRIDE
            obs, _ = env.reset(seed=seed)
            if i == 0:
                angles = _replay_angles(env, cmd)
            _replay_physics(env, cmd[:step], rows[i][1], angles=angles)
            _check_boundary(env, seed, step, rows[i][0])
            prev = (
                cmd[step - 1].reshape(-1, 6)
                if step
                else np.stack(list(obs["state"].values()))
            )
            if not step and profile != "legacy":
                prev = initial_command(prev, _targets(), a, b)
            first = _teacher(
                env, expert, prev, a, b, actions[i], close[i], phases[i], mask[i]
            )
            if not np.array_equal(first, refs[i]) or not np.array_equal(
                phases[i, 0], student[step]
            ):
                raise RuntimeError(f"Teacher replay mismatch at {task} {seed} {step}")
    finally:
        env.close()
    windows = np.full(
        ((len(cmd) + STRIDE - 1) // STRIDE, STRIDE, arms), "", dtype=phases.dtype
    )
    available = np.zeros(len(windows), bool)
    available[ids] = True
    windows[ids] = phases[:, :STRIDE]
    tags = recovery_signals(student, windows)
    selected = choose(
        windows,
        np.random.default_rng(seed),
        task=task,
        recovery=tags,
        available=available,
    )
    ix = np.searchsorted(ids, selected)
    used, h = np.unique(history[ix], return_inverse=True)
    h = h.reshape(-1, 4)
    xy, vis, held = [np.stack([rows[i][k] for i in ix]) for k in (2, 3, 4)]
    samples = make_windows(
        task, h, states[used][h], actions[ix], close[ix], mask[ix], xy, vis, held
    )
    pending = path.with_suffix(".pending")
    frames = np.memmap(
        pending, dtype=np.uint8, mode="r", shape=(len(states), arms + 1, 144, 192, 3)
    )
    result.update(
        replay_seconds=time.monotonic() - start,
        queries=len(ids),
        saved=len(ix),
        version=VERSION,
        sampler=SAMPLER_VERSION,
        budget=budget,
        small=small,
        limit=limit,
    )
    np.savez(
        path.with_suffix(".npz"),
        row=json.dumps(result),
        steps=selected * STRIDE,
        phases=phases[ix],
        recovery=tags[selected],
        commands=cmd,
        a=a,
        b=b,
        student_phases=student,
        candidates=ids * STRIDE,
    )
    save_windows(path, samples, frames[used].transpose(0, 1, 4, 2, 3))
    pending.unlink()
    return result


def _run_worker(conn, slot, diagnostics=False):
    cv2.setNumThreads(1)
    # Keep Vulkan resources alive between worlds. Every episode still gets
    # a new scene, camera components, physics system and seeded parameters.
    render_context = sapien.render.RenderSystem()
    buf = np.frombuffer(slot, np.uint8).reshape(SLOT)

    def ask(task, step, frame, state):
        buf[: len(frame)] = frame
        conn.send(("query", task, step, state))
        return conn.recv()

    try:
        while (job := conn.recv()) is not None:
            result, payload = episode(job, ask, diagnostics=diagnostics)
            conn.send(("done", result, payload))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:  # noqa: BLE001 - forward the worker traceback to the parent
        conn.send(("error", traceback.format_exc()))
    finally:
        conn.close()
        del render_context


class ParallelCollector:
    """One shared-memory frame slot per simulator. Never send CUDA state to a worker."""

    def __init__(self, streams=6, workers=12, wait_ms=1.5, *, diagnostics=False):
        if min(streams, workers) < 1:
            raise ValueError("Expected positive pool sizes")
        self.streams, self.workers, self.wait_ms = streams, workers, wait_ms
        self.diagnostics = diagnostics
        self.context = get_context("spawn")
        self.processes = {}
        self.slots = {}
        self.pool = None

    def __enter__(self):
        ctx = self.context
        self.pool = ProcessPoolExecutor(self.workers, mp_context=ctx)
        for _ in range(self.streams):
            parent, child = ctx.Pipe()
            slot = ctx.RawArray("B", int(np.prod(SLOT)))
            proc = ctx.Process(target=_run_worker, args=(child, slot, self.diagnostics))
            proc.start()
            child.close()
            self.processes[parent] = proc
            self.slots[parent] = np.frombuffer(slot, np.uint8).reshape(SLOT)
        return self

    def __exit__(self, *exc):
        for conn in self.processes:
            conn.close()
        for proc in self.processes.values():
            proc.join(timeout=2)
            if proc.is_alive():
                proc.terminate()
                proc.join()
        self.pool.shutdown(cancel_futures=True)

    def collect(self, jobs, predict, finished=None, *, streams=None):
        if streams is not None and not 1 <= streams <= self.streams:
            raise ValueError("Invalid number of active simulators")
        waiting = set(list(self.processes)[:streams])
        indices = {c: i for i, c in enumerate(self.processes)}
        jobs = iter(jobs)
        active = set()
        pending = set()
        results = []

        def emit(row):
            results.append(row)
            if finished is not None:
                finished(row)

        while True:
            for f in list(pending):
                if f.done():
                    pending.remove(f)
                    emit(f.result())
            while waiting and len(pending) < self.workers * 2:
                job = next(jobs, None)
                if job is None:
                    break
                c = waiting.pop()
                if hasattr(predict, "start_episode"):
                    predict.start_episode(indices[c], job[1])
                c.send(job)
                active.add(c)
            if not active:
                if not pending:
                    break
                wait(pending, return_when=FIRST_COMPLETED)
                continue
            incoming = ready(active, timeout=2)
            if not incoming:
                if any(not self.processes[c].is_alive() for c in active):
                    raise RuntimeError("Rollout worker lost")
                continue
            others = active.difference(incoming)
            if others and self.wait_ms:
                incoming += ready(others, timeout=self.wait_ms / 1000)
            groups = {}
            for c in incoming:
                kind, *data = c.recv()
                if kind == "error":
                    raise RuntimeError(data[0])
                if kind == "done":
                    row, payload = data
                    if hasattr(predict, "choices"):
                        row["member_ids"] = predict.choices[indices[c]]
                    active.remove(c)
                    waiting.add(c)
                    if payload is None:
                        emit(row)
                    else:
                        pending.add(self.pool.submit(replay, payload))
                else:
                    task, step, state = data
                    groups.setdefault(len(state), []).append((c, task, step, state))
            for arms, group in groups.items():
                inputs = [
                    (
                        indices[c],
                        TASKS.index(task),
                        step,
                        self.slots[c][: arms + 1],
                        state,
                    )
                    for c, task, step, state in group
                ]
                actions = predict(inputs)
                if (
                    actions.shape != (len(group), STRIDE, arms, 6)
                    or not np.isfinite(actions).all()
                ):
                    raise RuntimeError("Invalid policy batch")
                for (c, *_), plan in zip(group, actions, strict=True):
                    c.send(plan)
        return results
