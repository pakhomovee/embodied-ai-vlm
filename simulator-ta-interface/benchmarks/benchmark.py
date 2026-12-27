"""Run the simulator console loop in isolated processes, one per episode."""
from collections.abc import Mapping
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTED = ROOT / "scripted_policy/scripted_policy_eval.py"
POLICY = SCRIPTED
OUTPUT = ROOT / "benchmarks" / POLICY.parent.name
SEEDS = range(10)
TASKS = ("lift", "stack", "sort")
WORKERS = 3
NORMALIZED = True


class CurrentImages(Mapping):
    """Only for policies that read views synchronously and never retain frames."""

    def __init__(self, controller, task):
        import run
        self.keys_available = run.console.TASKS[task].camera_roles
        self.controller = controller
        self.env = controller.simulation.env
        self.step = self.env.steps
        self.cache = {}

    def __len__(self):
        return len(self.keys_available)

    def __iter__(self):
        return iter(self.keys_available)

    def __getitem__(self, key):
        if key not in self.keys_available:
            raise KeyError(key)
        if key not in self.cache:
            if self.step != self.env.steps:
                raise RuntimeError("Deferred camera requested after the simulation advanced")
            frame = self.env._capture_views([key])[key]
            self.cache[key] = self.controller.prepare_frame(frame).copy()
        return self.cache[key]


def episode(job):
    task, seed = job
    row = dict(task=task, seed=seed, steps=0, result="error")
    started = time.monotonic()
    with (
        (OUTPUT / f"{task}-{seed}.log").open("w", buffering=1) as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        sys.path.insert(0, str(ROOT))
        import run
        if sys.platform == "darwin":
            import mac_offscreen
            mac_offscreen.prepare()
        run.SHOW_3D = False
        run.POLICY = POLICY
        run.NORMALIZED = NORMALIZED
        controller = run.SimController()
        station = controller.simulation
        # Everything runs on the child's main thread. Keep simulation time,
        # camera capture and policy checks, skip GUI dispatch and real-time pacing.
        controller.transact = controller.gate.call
        controller.gate.latched.wait = lambda timeout: False
        controller.set_simulation_task(task)
        env = run.ENVS[task]
        reset = env.reset
        # A failed scene reset is an infrastructure failure, not a policy result.
        with patch.object(env, "reset", lambda self: reset(self, seed=seed)):
            controller.execute_operation("home", task)
        try:
            if POLICY == SCRIPTED and station.env.camera_buffer is None:
                station.env.capture_images = False
                controller.images = lambda name: CurrentImages(controller, name)
            controller.execute_operation("check", task)
            message = controller.execute_operation("run", task)
            print(message)
            row["result"] = message.split(": ", 1)[1].split(" after ")[0]
        except Exception as exc:
            traceback.print_exc()
            row["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            row["steps"] = getattr(station.env, "steps", 0)
            station.close()
    row["seconds"] = round(time.monotonic() - started, 2)
    return row


def summarize():
    from report import report

    software = str(ROOT / "benchmarks/software.json")
    driver = "SwiftShader (CPU)" if os.getenv("VK_ICD_FILENAMES") == software else "system Vulkan"
    report(OUTPUT, POLICY, TASKS, SEEDS, NORMALIZED, driver)


if __name__ == "__main__":
    if not POLICY.is_file():
        raise FileNotFoundError(POLICY)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    jobs = [(task, seed) for seed in SEEDS for task in TASKS]
    print(f"Benchmark output: {OUTPUT}", flush=True)
    with (
        mp.get_context("spawn").Pool(WORKERS, maxtasksperchild=1) as pool,
        (OUTPUT / "results.jsonl").open("w") as out,
    ):
        for row in pool.imap_unordered(episode, jobs):
            print(row, flush=True)
            print(json.dumps(row), file=out, flush=True)
    summarize()
