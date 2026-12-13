"""Run each training simulator in its own process and collect steps over pipes."""
import os
import traceback
from multiprocessing import get_context
from time import monotonic

import numpy as np


_THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


class WorkerFailure:
    def __init__(self, text):
        self.text = text


def environment_worker(connection, task_name, model, targets, reward, overrides):
    from types import SimpleNamespace

    import cv2

    from so101.trainer.task import TrainingTask

    cv2.setNumThreads(1)
    task = None
    try:
        task = TrainingTask(task_name, model, targets, SimpleNamespace(**reward), list(overrides))
        while True:
            message = connection.recv()
            if message is None:
                break
            command, payload = message
            if command == "reset":
                task.reset(int(payload))
                connection.send(task.inputs)
            elif command == "summary":
                connection.send(task.episode())
            elif command == "step":
                critic, step_reward, terminated, truncated, info = task.step(payload)
                finished = bool(terminated or truncated)
                connection.send({
                    "critic": critic,
                    "reward": step_reward,
                    "terminated": bool(terminated),
                    "truncated": bool(truncated),
                    "applied_action": np.asarray(info["applied_action"], dtype=np.float32),
                    "episode": task.episode() if finished else None,
                    "reason": info["reason"],
                    "controls": info["controls"],
                    "limited_axes": info["limited_axes"],
                    "inputs": None if finished else task.inputs,
                })
            else:
                raise ValueError(f"Unknown environment command {command}")
    except Exception:
        try:
            connection.send(WorkerFailure(traceback.format_exc()))
        except Exception:
            pass
    finally:
        if task is not None:
            task.close()
        connection.close()


class EnvironmentPool:
    """One simulator process per environment. Commands are sent before any reply is read."""

    def __init__(self, count, task_name, model, targets, reward, overrides, *,
                 worker=environment_worker, context="spawn"):
        if count < 1:
            raise ValueError("Environment count must be positive")
        self.count = count
        self.observations = [None] * count
        self.processes = []
        self.connections = []
        ctx = get_context(context)
        previous = {key: os.environ.get(key) for key in _THREAD_ENV}
        os.environ.update(dict.fromkeys(_THREAD_ENV, "1"))
        try:
            for index in range(count):
                parent, child = ctx.Pipe(duplex=True)
                process = ctx.Process(target=worker, name=f"env-{index}", daemon=True,
                                      args=(child, task_name, model, targets, reward, overrides))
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
        self.observations = self._recv_all()
        return self.observations

    def step(self, actions):
        prepared = (("step", np.ascontiguousarray(action, dtype=np.float32)) for action in actions)
        self._send_all(prepared)
        return self._recv_all()

    def step_at(self, indices, actions):
        """Step only live trajectories when some members of a group have finished."""
        for index, action in zip(indices, actions, strict=True):
            self._send(index, ("step", np.ascontiguousarray(action, dtype=np.float32)))
        return [self._recv(index) for index in indices]

    def summaries(self):
        self._send_all(("summary", None) for _ in range(self.count))
        return self._recv_all()

    def reset_at(self, indices, seeds):
        for index, seed in zip(indices, seeds, strict=True):
            self._send(index, ("reset", int(seed)))
        for index in indices:
            self.observations[index] = self._recv(index)

    def close(self):
        connections, processes = self.connections, self.processes
        self.connections, self.processes = [], []
        for connection in connections:
            try:
                connection.send(None)
            except (BrokenPipeError, OSError):
                pass
        # A worker blocked on a large reply cannot see the shutdown message until that reply is read.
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
            raise RuntimeError(f"Expected {self.count} environment commands, got {len(messages)}")
        for index, message in enumerate(messages):
            self._send(index, message)

    def _send(self, index, message):
        try:
            self.connections[index].send(message)
        except (BrokenPipeError, OSError):
            self.processes[index].join(timeout=1)
            code = self.processes[index].exitcode
            raise RuntimeError(f"Environment worker {index} exited with code {code}") from None

    def _recv_all(self):
        return [self._recv(index) for index in range(self.count)]

    def _recv(self, index):
        try:
            message = self.connections[index].recv()
        except (EOFError, ConnectionResetError, OSError):
            self.processes[index].join(timeout=1)
            code = self.processes[index].exitcode
            raise RuntimeError(f"Environment worker {index} exited with code {code}") from None
        if isinstance(message, WorkerFailure):
            raise RuntimeError(f"Environment worker {index} failed:\n{message.text}")
        return message
