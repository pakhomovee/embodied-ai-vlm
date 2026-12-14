"""Step closed-loop evaluation episodes in separate simulator processes."""
import os
import traceback
from collections import deque
from multiprocessing import get_context
from time import monotonic

import numpy as np


_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


class WorkerFailure:
    def __init__(self, text):
        self.text = text


def evaluation_worker(connection, task_name, overrides, targets):
    from collections import Counter

    import cv2

    from so101.actuator.targets import JointTargets
    from so101.evaluation.placement import RelaxedPlacement
    from so101.evaluation.rollouts import EpisodeDiagnostics, episode_metrics, make_env
    from so101.simulator.pickup import PickupTracker

    cv2.setNumThreads(1)
    env = None
    try:
        env = make_env(task_name, list(overrides))
        limits = JointTargets(**targets)
        checked = False
        pickup = observe_tick = interrupts = None
        seed = None
        while True:
            message = connection.recv()
            if message is None:
                break
            command, payload = message
            if command == "reset":
                seed = int(payload)
                env.capture_images = True
                obs, _ = env.reset(seed=seed)
                if not checked:
                    limits.validate_drive(env.drives["right"])
                    checked = True
                if env.task == "stack":
                    relaxed = RelaxedPlacement(env.required_ticks)
                    pickup, observe_tick = env.pickup, relaxed.observe
                else:
                    initial, _ = env.measure()
                    pickup = PickupTracker(env.station.scene.physics_hz, initial)
                    observe_tick = pickup.observe
                interrupts = Counter()
                diagnostics = EpisodeDiagnostics(env, obs["state"]["right_arm"].copy(), limits)
                connection.send({"done": False, "observation": obs})
            elif command == "step":
                proposals, actions = payload
                for index, (proposal, action) in enumerate(zip(proposals, actions, strict=True)):
                    env.capture_images = index == len(actions) - 1
                    raw = limits.lower + limits.span * (proposal + 1) / 2
                    next_obs, reward, terminated, _, info = env.step(action, observe_tick=observe_tick)
                    diagnostics.observe(raw, action, obs, next_obs, info, pickup)
                    obs = next_obs
                    interrupts.update(info.get("hold_interruptions", ()))
                    if env.done:
                        break
                if env.done:
                    result = episode_metrics(env, seed, info, reward, terminated, pickup, interrupts)
                    if env.task == "stack":
                        result["relaxed_stack"] = relaxed.reached
                    result.update(diagnostics.metrics())
                    connection.send({"done": True, "result": result})
                else:
                    connection.send({"done": False, "observation": obs})
            else:
                raise ValueError(f"Unknown evaluation command {command}")
    except Exception:
        try:
            connection.send(WorkerFailure(traceback.format_exc()))
        except Exception:
            pass
    finally:
        if env is not None:
            env.close()
        connection.close()


class EvaluationPool:
    """One simulator process per active validation episode."""

    def __init__(self, count, task_name, overrides, targets, *, worker=evaluation_worker, context="spawn"):
        if count < 1:
            raise ValueError("Evaluation workers must be positive")
        self.count = count
        self.processes = []
        self.connections = []
        ctx = get_context(context)
        previous = {key: os.environ.get(key) for key in _THREAD_ENV}
        os.environ.update(dict.fromkeys(_THREAD_ENV, "1"))
        try:
            for index in range(count):
                parent, child = ctx.Pipe(duplex=True)
                process = ctx.Process(target=worker, name=f"eval-{index}", daemon=True,
                                      args=(child, task_name, overrides, targets))
                process.start()
                child.close()
                self.processes.append(process)
                self.connections.append(parent)
        except Exception:
            self.close()
            raise
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def reset(self, seeds):
        self._send_all(("reset", int(seed)) for seed in seeds)
        return [reply["observation"] for reply in self._recv_all()]

    def reset_at(self, indices, seeds):
        for index, seed in zip(indices, seeds, strict=True):
            self._send(index, ("reset", int(seed)))
        return [self._recv(index)["observation"] for index in indices]

    def step_at(self, indices, blocks):
        for index, block in zip(indices, blocks, strict=True):
            self._send(index, ("step", block))
        return [self._recv(index) for index in indices]

    def close(self):
        connections, processes = self.connections, self.processes
        self.connections, self.processes = [], []
        for connection in connections:
            try:
                connection.send(None)
            except (BrokenPipeError, OSError):
                pass
        deadline = monotonic() + 5
        for connection, process in zip(connections, processes, strict=True):
            while process.is_alive() and monotonic() < deadline:
                if not connection.poll(0.05):
                    continue
                try:
                    connection.recv()
                except (EOFError, OSError):
                    break
        for process in processes:
            process.join(timeout=0.2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
        for connection in connections:
            connection.close()

    def _send_all(self, messages):
        messages = list(messages)
        if len(messages) != self.count:
            raise RuntimeError(f"Expected {self.count} evaluation commands, got {len(messages)}")
        for index, message in enumerate(messages):
            self._send(index, message)

    def _send(self, index, message):
        try:
            self.connections[index].send(message)
        except (BrokenPipeError, OSError):
            self.processes[index].join(timeout=1)
            code = self.processes[index].exitcode
            raise RuntimeError(f"Evaluation worker {index} exited with code {code}") from None

    def _recv_all(self):
        return [self._recv(index) for index in range(self.count)]

    def _recv(self, index):
        try:
            message = self.connections[index].recv()
        except (EOFError, ConnectionResetError, OSError):
            self.processes[index].join(timeout=1)
            code = self.processes[index].exitcode
            raise RuntimeError(f"Evaluation worker {index} exited with code {code}") from None
        if isinstance(message, WorkerFailure):
            raise RuntimeError(f"Evaluation worker {index} failed:\n{message.text}")
        return message


def batched_actions(policy, histories, observations, queues):
    import torch

    from so101.policy.observation import PROMPTS

    # With matching stride we can send the whole block and only observe its end.
    block = policy.execute == policy.history.stride
    encoded, ready = [], []
    for history, observation, queue in zip(histories, observations, queues, strict=True):
        if observation["prompt"] != PROMPTS[policy.task]:
            raise ValueError(f"Checkpoint expects the {policy.task} prompt")
        item = history.encode(observation)
        if not queue:
            encoded.append(item)
            ready.append(queue)
    if ready:
        batch = {key: torch.as_tensor(np.stack([item[key] for item in encoded]), device=policy.device)
                 for key in encoded[0]}
        with torch.inference_mode():
            plans = (policy.predict_chunk(batch)[:, :policy.execute] if policy.execute else
                     policy.actor(**batch)[0].tanh().unsqueeze(1))
        for queue, plan in zip(ready, plans.cpu().numpy(), strict=True):
            queue.extend(plan)
    length = policy.execute if block else 1
    blocks = []
    for history, queue in zip(histories, queues, strict=True):
        proposals = np.stack([queue.popleft() for _ in range(length)])
        actions = np.stack([history.command(proposal) for proposal in proposals])
        blocks.append((proposals, actions))
    return blocks


def evaluate_parallel(policy, seeds, overrides, workers, *, worker=evaluation_worker, context="spawn"):
    from so101.policy.observation import ObservationHistory

    count = min(int(workers), len(seeds))
    limits = policy.history.targets
    targets = {"lower": limits.lower.tolist(), "upper": limits.upper.tolist(),
               "slew": limits.slew.tolist(), "label_epsilon": limits.epsilon}
    pool = EvaluationPool(count, policy.task, list(overrides), targets, worker=worker, context=context)
    try:
        pending = list(seeds)
        initial = pending[:count]
        del pending[:count]
        observations = pool.reset(initial)
        slot_seeds = list(initial)
        stride = 1 if policy.execute == policy.history.stride else policy.history.stride
        histories = [ObservationHistory(limits, policy.history.size, stride) for _ in range(count)]
        queues = [deque() for _ in range(count)]
        collected = []
        while any(seed is not None for seed in slot_seeds):
            live = [index for index, seed in enumerate(slot_seeds) if seed is not None]
            blocks = batched_actions(policy, [histories[index] for index in live],
                                      [observations[index] for index in live], [queues[index] for index in live])
            replies = pool.step_at(live, blocks)
            restart_indices, restart_seeds = [], []
            for index, reply in zip(live, replies, strict=True):
                if not reply["done"]:
                    observations[index] = reply["observation"]
                    continue
                collected.append(reply["result"])
                if pending:
                    seed = pending.pop(0)
                    slot_seeds[index] = seed
                    histories[index].reset()
                    queues[index].clear()
                    restart_indices.append(index)
                    restart_seeds.append(seed)
                else:
                    slot_seeds[index] = None
            if restart_indices:
                restarted = pool.reset_at(restart_indices, restart_seeds)
                for index, observation in zip(restart_indices, restarted, strict=True):
                    observations[index] = observation
    finally:
        pool.close()
    by_seed = {episode["seed"]: episode for episode in collected}
    return [by_seed[seed] for seed in seeds]
