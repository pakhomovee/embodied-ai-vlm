"""Run isolated calibration-error trials for Lift and Stack."""

import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, count
from pathlib import Path
from tempfile import TemporaryDirectory

OUTPUT = Path(__file__).resolve().parent / "results.csv"
FINAL = OUTPUT.parent.parent
sys.path.insert(0, str(FINAL))

from evaluate_lift_stack import (  # noqa: E402
    HEADLESS_SETUP,
    TIMEOUT_SECONDS,
    renderer_environment,
)
from joint_calibration import seeded_perturbation  # noqa: E402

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

task, scene_seed, offset_option, offsets = sys.argv[1:]
try:
    passed = simulate(
        task, seed=int(scene_seed), display=False,
        **{offset_option: json.loads(offsets)},
    )
except (MotionStalled, TargetUnavailable) as exc:
    print(exc)
    passed = False
raise SystemExit(0 if passed else 2)
"""


def run_trial(
    task, level, seed, env, *,
    perturbation=seeded_perturbation,
    offset_option="joint_calibration_error_deg",
    unit="°",
):
    scene_seed, offsets = perturbation(seed, level)
    offsets_json = json.dumps(offsets.tolist())
    try:
        child = subprocess.run(
            [sys.executable, "-u", "-c", CHILD, task, str(scene_seed), offset_option, offsets_json],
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
    print(f"{level}{unit} {task} seed {seed}: {outcome}", flush=True)
    return level, task, seed, scene_seed, offsets_json, outcome, output


def main(
    levels=None, first_seed=FIRST_SEED, output=OUTPUT, trials_per_task=TRIALS_PER_TASK,
    *, fields=FIELDS, trial=run_trial,
):
    sweep = levels is None
    if sweep:
        levels = chain((0,), (2**exponent for exponent in count()))
    print(f"Results at {output}", flush=True)
    seeds = count(first_seed)
    with TemporaryDirectory(prefix="calibration-benchmark-renderer-") as temporary:
        env = renderer_environment(Path(temporary))
        for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[variable] = "1"
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(FINAL), env.get("PYTHONPATH"))))
        with output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(fields)
            with ThreadPoolExecutor(max_workers=WORKERS) as workers:
                for level in levels:
                    trials = [
                        workers.submit(trial, task, level, next(seeds), env)
                        for task in TASKS
                        for _ in range(trials_per_task)
                    ]
                    outcomes = []
                    for future in trials:
                        row = future.result()
                        writer.writerow(row)
                        file.flush()
                        outcomes.append(row[-2])
                    if any(outcome in ("error", "timeout") for outcome in outcomes):
                        print("Sweep interrupted by a simulator error or timeout.", file=sys.stderr)
                        return 1
                    if sweep and all(outcome == "fail" for outcome in outcomes):
                        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
