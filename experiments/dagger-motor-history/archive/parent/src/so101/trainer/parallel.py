"""Spawn-safe rollout and replay workers. Only the inference coordinator needs torch."""

import json
import os
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from functools import lru_cache
from multiprocessing import get_context
from multiprocessing.connection import wait as ready

import cv2
import numpy as np
import sapien

from so101.actuator.gripper import BinaryGripper, CalibratedGripper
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
from so101.expert import refined_sampling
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

from so101.trainer.motor import Execution, disable_builtin_queue, reconstruct, update_history

VERSION = 9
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


def _expert_anchor(env, previous, targets, a, b):
    """At reset there is no acknowledged command. Settled feedback can exceed travel."""
    if env.steps or not env.drives["right"].calibrated:
        return previous
    limits = np.stack([env.drives[side].limits for side in env.arms])
    bounded = np.clip(previous, limits[..., 0], limits[..., 1])
    if np.array_equal(previous, bounded):
        return previous
    return initial_command(bounded, targets, a, b)


def episode(job, query, *, diagnostics=False):
    task, seed, path, small, limit, budget, *profiles = job
    profile = profiles[0] if profiles else "sim2real"
    env, a, b, offsets = setup(
        task, seed, small=small, limit=limit, training=path is not None, profile=profile,
        station_setup=profiles[1] if len(profiles) > 1 else "track1",
    )
    condition = profiles[2]
    disable_builtin_queue(env)
    targets = _targets()
    expert = EXPERTS[task](targets, binary_gripper=True)
    gripper = BinaryGripper()
    obs, reset = env.reset(seed=seed)
    calibrated = CalibratedGripper() if env.drives["right"].calibrated else None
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
    refined = train and profile in domain.MIXES
    initial = previous.copy()
    limits = np.stack([drive.limits for drive in env.drives.values()])
    motors = Execution(seed, condition, limits, np.stack(list(obs["state"].values())), env.config.max_steps)
    assert env.pending_targets is None and calibrated
    motor = np.zeros((len(env.arms),16,11),dtype=np.float32)
    pairs = []
    readings = []
    positions, intents, wanted = [], [], []
    u = report(previous, a, b)
    bits = np.zeros(len(env.arms), bool)
    rows, frames, states, phases, commands, refs = [], [], [], [], [], []
    started = time.monotonic()
    while not env.done:
        measured = np.stack(list(obs["state"].values()))
        feedback = report(measured, a, b)
        feedback[:, :5] += domain.sensor_noise(env.domain, env.steps, a.shape)
        state = np.column_stack((feedback, bits))
        if train:
            pairs.append(motor.copy())
        frame = domain.corrupt(_capture(env.world, cameras, small), env.domain["cameras"], seed, env.steps)
        if train:
            frames.append(frame)
            states.append(state)
            centers = np.stack([env.cubes[r].pose.p for r in env.roles])
            positions.append(centers)
            xy, _, vis, _ = projection.read(centers)
            grasp = [
                [env.grasp(env.contacts(env.cubes[r]), s)[1] for r in env.roles]
                for s in env.arms
            ]
            rows.append((branch_state(env), _score_snapshot(env), xy, vis, grasp))
        plan = query(task, env.steps, frame, np.column_stack((state, motor.reshape(len(motor),-1))))
        for k, pred in enumerate(plan):
            if train:
                anchor = _expert_anchor(env, previous, targets, a, b)
                ref = expert.act(env, anchor.ravel()).reshape(-1, 6)
                phases.append(arm_phases(expert, env.arms))
                if k == 0:
                    refs.append(feasible_command(ref, anchor, targets, a, b))
                    wanted.append([expert.close_intents[s] for s in env.arms])
            bits = pred[:, 5] > 0
            goal = np.clip(
                pred[:, :5], u[:, :5] - targets.slew[:5], u[:, :5] + targets.slew[:5]
            )
            u[:, :5] = np.clip(goal, targets.lower[:5], targets.upper[:5])
            physical = u.copy()
            physical[:, :5] = a * u[:, :5] + b
            if calibrated:
                # Match the teacher's intersection of follower and reported
                # limits. Start the next slew from the acknowledged action.
                physical = feasible_command(physical, previous, targets, a, b)
            for j in range(len(bits)):
                if calibrated:
                    physical[j, 5] = calibrated.follower_target(
                        env.drives[env.arms[j]], previous[j, 5], measured[j, 5],
                        close=bits[j], step=env.steps,
                    )
                    continue
                physical[j, 5] = gripper.target(
                    previous[j, 5], measured[j, 5], close=bits[j], step=env.steps
                )
            tick = env.steps
            driven = motors.apply(tick, physical)
            obs, _, _, _, info = env.step(driven.ravel(), observe_tick=tracker)
            previous = motors.issued[tick].copy()
            u = report(previous, a, b)
            measured = np.stack(list(obs["state"].values()))
            obs_feedback = report(measured, a, b)
            obs_feedback[:, :5] += domain.sensor_noise(env.domain, env.steps, a.shape)
            update_history(motor,u,obs_feedback)
            if train:
                commands.append(np.asarray(info["applied_action"],np.float32))
                readings.append(obs_feedback[:,:5].copy())
                intents.append(bits)
            if env.done:
                break
    result = {
        "task": task,
        "motor": motors.summary(),
        "seed": seed,
        "reason": info["reason"],
        "steps": env.steps,
        "seconds": time.monotonic() - started,
        "domain": domain.manifest(env.config, env.domain, a, b, offsets),
        "spawn": reset["spawn"],
    }
    if refined and os.getenv("SO101_UNWEDGE", "1") == "1":
        result["lift_retry"] = True
    if refined and os.getenv("SO101_HIGH_CLEARANCE", "1") == "1":
        result["lift_clearance"] = True
    if tracker is not None:
        result["milestones"] = tracker.summary(env, info)
    env.close()
    if not train:
        return result, None
    student = np.asarray(phases)
    if refined:
        candidates, data = refined_sampling.shortlist(env, seed, student, commands, refs, positions,
                                                       intents, wanted, budget, initial)
    else:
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
    assert refined
    trace=dict(issued=motors.issued[:len(commands)].copy(),readings=np.stack(readings),
               pairs=np.stack(pairs)[candidates],initial=initial)
    return result, (*payload, data, trace)


def _teacher(env, expert, previous, a, b, actions, close, phases, mask, pending):
    expert.reset(resume_motion=True)
    previous = _expert_anchor(env, previous, expert.targets, a, b)
    for k in range(len(mask)):
        goal = expert.act(env, previous.ravel()).reshape(-1, 6)
        q = feasible_command(goal, previous, expert.targets, a, b)
        if not k:
            first = q.copy()
        phases[k] = arm_phases(expert, env.arms)
        close[k] = [expert.close_intents[s] for s in env.arms]
        actions[k] = report(q, a, b)[:, :5]
        mask[k] = True
        # The student cannot recall targets already in the delay line. The
        # expert controls the jaw now, and the arm after the queue drains.
        actual = q.copy()
        if k < len(pending):
            actual[:,:5] = pending[k]
        info = env.step(actual.ravel())[-1]
        if not np.array_equal(actual.ravel(), info["applied_action"]):
            raise RuntimeError("Clipped teacher action")
        previous = initial_command(actual,expert.targets,a,b) if k < len(pending) else q
        if env.done:
            break
    return first


def _branch(env, expert, prev, a, b, actions, close, phases, mask, pending):
    """Branch the exact contact solver state in an isolated, CPU-only process."""
    receive, send = get_context("fork").Pipe(duplex=False)
    pid = os.fork()
    if pid == 0:
        try:
            receive.close()
            first = _teacher(env, expert, prev, a, b, actions, close, phases, mask, pending)
            send.send((first, actions, close, phases, mask))
        except BaseException:
            send.send(traceback.format_exc())
        finally:
            os._exit(0)
    send.close()
    try:
        result = receive.recv()
    finally:
        receive.close()
        _, status = os.waitpid(pid, 0)
    if status or isinstance(result, str):
        raise RuntimeError(f"Failed expert branch: {status} {result}")
    first, actions[:], close[:], phases[:], mask[:] = result
    return first


def replay(payload):
    start = time.monotonic()
    job, student, ids, history, states, cmd, rows, refs, result, *extra = payload
    task, seed, path, small, limit, budget, *profiles = job
    profile = profiles[0] if profiles else "sim2real"
    env, a, b, offsets = setup(task, seed, physics=True, limit=limit, profile=profile,
                               station_setup=profiles[1] if len(profiles) > 1 else "track1")
    disable_builtin_queue(env)
    trace = extra[1]
    delay, scheduled = reconstruct(result["motor"], trace["issued"], cmd)
    if domain.manifest(env.config, env.domain, a, b, offsets) != result["domain"]:
        raise RuntimeError(f"Replay settings changed at {seed}")
    arms = len(env.arms)
    expert = EXPERTS[task](_targets(), binary_gripper=True)
    n = len(ids)
    mask = np.zeros((n, 30), bool)
    phases = np.full((n, 30, arms), "", dtype="U12")
    actions = np.zeros((n, 30, arms, 5), np.float32)
    close = np.zeros_like(phases, dtype=bool)
    fork = os.getenv("SO101_FORK_REPLAY") == "1"
    previous_step = 0
    try:
        for i, idx in enumerate(ids):
            step = idx * STRIDE
            if i == 0 or not fork:
                obs, _ = env.reset(seed=seed)
            if i == 0:
                angles = _replay_angles(env, cmd)
                if fork and (not os.getenv("SO101_CPU_MESH") or len(os.listdir("/proc/self/task")) != 1):
                    raise RuntimeError("Branching needs a single-threaded CPU-only replay worker")
            if fork:
                _replay_physics(env, cmd[previous_step:step], rows[i][1], angles=angles[previous_step:step])
                env.steps, env.physics_ticks = step, step*env.substeps
                previous_step = step
            else:
                _replay_physics(env, cmd[:step], rows[i][1], angles=angles)
            _check_boundary(env, seed, step, rows[i][0])
            prev = (
                trace["issued"][step - 1].reshape(-1,6)
                if step
                else np.stack(list(obs["state"].values()))
            )
            if not step and profile != "legacy":
                prev = initial_command(prev, _targets(), a, b)
            first = (_branch if fork else _teacher)(
                env, expert, prev, a, b, actions[i], close[i], phases[i], mask[i], scheduled[step:step+delay]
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
    if extra:
        result.update(replay_seconds=time.monotonic()-start, version=VERSION,
                      budget=budget, small=small, limit=limit)
        return refined_sampling.stage(path, env, result, extra[0], student, ids, history, states,
                                      cmd, rows, actions, close, mask, phases, tags, a, b, trace)
    raise RuntimeError("Missing motor history")


def _run_worker(conn, slot, diagnostics=False, index=0):
    cv2.setNumThreads(1)
    # Keep Vulkan resources alive between worlds. Every episode still gets
    # a new scene, camera components, physics system and seeded parameters.
    device = os.getenv("SO101_RENDER_DEVICE")
    if device:
        choices = device.split(",")
        device = os.environ["SO101_RENDER_DEVICE"] = choices[index % len(choices)]
    render_context = sapien.render.RenderSystem(device) if device else sapien.render.RenderSystem()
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

    def __init__(self, streams=6, workers=12, wait_ms=1.5, *, diagnostics=False,
                 recycle_after=0):
        if min(streams, workers) < 1:
            raise ValueError("Expected positive pool sizes")
        if recycle_after < 0:
            raise ValueError("Invalid renderer lifetime")
        self.recycle_after = recycle_after
        self.remaining = {}
        self.retired = []
        self.rotations = 0
        self.streams, self.workers, self.wait_ms = streams, workers, wait_ms
        self.diagnostics = diagnostics
        self.context = get_context("spawn")
        self.processes = {}
        self.slots = {}
        self.pool = None

    def __enter__(self):
        ctx = self.context
        self.pool = ProcessPoolExecutor(self.workers, mp_context=ctx)
        for i in range(self.streams):
            conn = self._spawn(i)
            # Offset the first retirements so the whole GPU never drains at once.
            if self.recycle_after:
                self.remaining[conn] = max(1, self.recycle_after - i)
        return self

    def _spawn(self, index):
        ctx = self.context
        parent, child = ctx.Pipe()
        slot = ctx.RawArray("B", int(np.prod(SLOT)))
        proc = ctx.Process(target=_run_worker, args=(child, slot, self.diagnostics, index))
        proc.start()
        child.close()
        self.processes[parent] = proc
        self.slots[parent] = np.frombuffer(slot, np.uint8).reshape(SLOT)
        if self.recycle_after:
            self.remaining[parent] = self.recycle_after
        return parent

    def _rotate(self, conn, index):
        # Called only on idle slots, after the final full episode was received.
        # Closing the pipe stops _run_worker. Let teardown overlap other scenes.
        conn.close()
        del self.slots[conn], self.remaining[conn]
        self.retired = [p for p in self.retired if p.is_alive()]
        self.retired.append(self.processes.pop(conn))
        self.rotations += 1
        return self._spawn(index)

    def __exit__(self, *exc):
        for conn in self.processes:
            conn.close()
        for proc in [*self.processes.values(), *self.retired]:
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
        assigned = {}
        last_activity = {}
        timeout = float(os.getenv("SO101_RENDER_TIMEOUT", "45"))
        started = set()
        attempts = {}
        retries = []

        def restart(c, message):
            job = assigned.pop(c)
            last_activity.pop(c, None)
            started.discard(c)
            seed = job[1]
            attempts[seed] = attempts.get(seed, 0)+1
            if attempts[seed] > 4:
                raise RuntimeError(f"Repeated renderer loss on seed {seed}: {message}")
            print(f"Recreating renderer and replaying seed {seed} from reset: {message}", file=sys.stderr, flush=True)
            active.remove(c)
            index = indices.pop(c)
            proc = self.processes.pop(c)
            self.slots.pop(c)
            self.remaining.pop(c, None)
            c.close()
            proc.join(timeout=.3)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=2)
            new = self._spawn(index)
            indices[new] = index
            waiting.add(new)
            retries.append(job)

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
                job = retries.pop() if retries else next(jobs, None)
                if job is None:
                    break
                c = waiting.pop()
                if self.recycle_after and self.remaining[c] == 0:
                    index = indices.pop(c)
                    assigned.pop(c, None)
                    last_activity.pop(c, None)
                    started.discard(c)
                    c = self._rotate(c, index)
                    indices[c] = index
                if hasattr(predict, "start_episode"):
                    predict.start_episode(indices[c], job[1])
                assigned[c] = job
                last_activity[c] = time.monotonic()
                c.send(job)
                active.add(c)
            if not active:
                if not pending:
                    break
                wait(pending, return_when=FIRST_COMPLETED)
                continue
            # A failed Vulkan fence can hang indefinitely without raising.
            # Retry only incomplete rollouts. Never retain a partial episode.
            stale = [c for c in active if time.monotonic() - last_activity[c] > (timeout if c in started else 45)]
            if stale:
                for c in stale:
                    restart(c, f"no simulator response for {time.monotonic()-last_activity[c]:.1f} seconds")
                continue
            incoming = ready(active, timeout=2)
            if not incoming:
                for c in list(active):
                    if not self.processes[c].is_alive():
                        restart(c, "rollout process exited")
                continue
            others = active.difference(incoming)
            if others and self.wait_ms:
                incoming += ready(others, timeout=self.wait_ms / 1000)
            groups = {}
            for c in incoming:
                try:
                    kind, *data = c.recv()
                except (EOFError, ConnectionResetError):
                    restart(c, "renderer disconnected")
                    continue
                last_activity[c] = time.monotonic()
                started.add(c)
                if kind == "error":
                    if "ErrorDeviceLost" in data[0]:
                        restart(c, "Vulkan device lost")
                        continue
                    raise RuntimeError(data[0])
                if kind == "done":
                    row, payload = data
                    if self.recycle_after:
                        self.remaining[c] -= 1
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
