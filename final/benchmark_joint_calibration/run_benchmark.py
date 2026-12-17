"""Sweep fixed joint calibration errors for Lift and Stack."""

import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, count
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

OUTPUT = Path(__file__).resolve().parent / "results.csv"
FINAL = OUTPUT.parent.parent
sys.path.insert(0, str(FINAL))

from evaluate_lift_stack import (  # noqa: E402
    HEADLESS_SETUP,
    TIMEOUT_SECONDS,
    renderer_environment,
)

TASKS = ("lift", "stack")
TRIALS_PER_TASK = 4
FIRST_SEED = 1000
WORKERS = 3
FIELDS = (
    "noise_bound_deg", "task", "seed", "scene_seed", "offsets_deg", "outcome", "output",
)
CHILD = HEADLESS_SETUP + """
import json
from simulation import simulate
from tasks import MotionStalled, TargetUnavailable

task, scene_seed, offsets = sys.argv[1:]
try:
    passed = simulate(
        task, seed=int(scene_seed), display=False,
        joint_calibration_error_deg=json.loads(offsets),
    )
except (MotionStalled, TargetUnavailable) as exc:
    print(exc)
    passed = False
raise SystemExit(0 if passed else 2)
"""


def run_trial(task, level, seed, env):
    scene_rng, noise_rng = np.random.SeedSequence(seed).spawn(2)
    scene_seed = int(scene_rng.generate_state(1)[0])
    offsets = np.random.default_rng(noise_rng).uniform(-level, level, size=5)
    offsets_json = json.dumps(offsets.tolist())
    try:
        child = subprocess.run(
            [sys.executable, "-u", "-c", CHILD, task, str(scene_seed), offsets_json],
            cwd=FINAL,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=TIMEOUT_SECONDS,
        )
        outcome = {0: "pass", 2: "fail"}.get(child.returncode, "error")
        output = child.stdout.decode(errors="replace")
    except subprocess.TimeoutExpired as exc:
        outcome = "timeout"
        output = (exc.stdout or b"").decode(errors="replace")
    print(f"{level}° {task} seed {seed}: {outcome}", flush=True)
    return level, task, seed, scene_seed, offsets_json, outcome, output


def main():
    print(f"Results at {OUTPUT}", flush=True)
    seeds = count(FIRST_SEED)
    with TemporaryDirectory(prefix="joint-calibration-renderer-") as temporary:
        env = renderer_environment(Path(temporary))
        for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[variable] = "1"
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(FINAL), env.get("PYTHONPATH"))))
        with OUTPUT.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(FIELDS)
            with ThreadPoolExecutor(max_workers=WORKERS) as workers:
                for level in chain((0,), (2**exponent for exponent in count())):
                    trials = [
                        workers.submit(run_trial, task, level, next(seeds), env)
                        for task in TASKS
                        for _ in range(TRIALS_PER_TASK)
                    ]
                    outcomes = []
                    for trial in trials:
                        row = trial.result()
                        writer.writerow(row)
                        file.flush()
                        outcomes.append(row[-2])
                    if any(outcome in ("error", "timeout") for outcome in outcomes):
                        print("Sweep interrupted by a simulator error or timeout.", file=sys.stderr)
                        return 1
                    if all(outcome == "fail" for outcome in outcomes):
                        return 0


if __name__ == "__main__":
    raise SystemExit(main())
