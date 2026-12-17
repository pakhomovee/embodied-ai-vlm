"""Run the Track 1 randomized simulator benchmark."""

import csv
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

OUTPUT = Path(__file__).resolve().parent
FINAL = OUTPUT.parent
sys.path.insert(0, str(FINAL))

from evaluate_lift_stack import (  # noqa: E402
    HEADLESS_SETUP,
    TIMEOUT_SECONDS,
    renderer_environment,
)

CONFIGURATIONS = (("lift", "red"), ("stack", "red"), ("sort", "red"), ("sort", "green"))
SEEDS = range(20)
WORKERS = 3
CHILD = HEADLESS_SETUP + """
from simulation import simulate

task, color, seed = sys.argv[1:]
passed = simulate(task, profile="default", color=color, mode="auto", seed=int(seed), display=False)
raise SystemExit(0 if passed else 2)
"""
FIELDS = ("task", "right_color", "seed", "outcome", "seconds", "detail", "output")


def run_trial(task, color, seed, env):
    started = time.monotonic()
    try:
        child = subprocess.run(
            [sys.executable, "-u", "-c", CHILD, task, color, str(seed)],
            cwd=FINAL,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=TIMEOUT_SECONDS,
            text=True,
            errors="replace",
        )
        outcome = {0: "pass", 2: "fail"}.get(child.returncode, "error")
        detail = f"Simulator exited with status {child.returncode}" if outcome == "error" else ""
        output = child.stdout
    except subprocess.TimeoutExpired as exc:
        outcome = "timeout"
        detail = f"Exceeded {TIMEOUT_SECONDS} seconds"
        output = (exc.stdout or b"").decode(errors="replace")
    right_color = color if task == "sort" else ""
    seconds = round(time.monotonic() - started, 2)
    return task, right_color, seed, outcome, seconds, detail, output


def main(configurations=CONFIGURATIONS, results_path=OUTPUT / "results.csv"):
    print(f"Results at {results_path}", flush=True)
    with TemporaryDirectory(prefix="track1-benchmark-renderer-") as temporary:
        env = renderer_environment(Path(temporary))
        for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
            env[variable] = "1"
        env["PYTHONPATH"] = os.pathsep.join(
            filter(None, (str(FINAL), env.get("PYTHONPATH")))
        )
        with results_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(FIELDS)
            with ThreadPoolExecutor(max_workers=WORKERS) as workers:
                trials = [
                    workers.submit(run_trial, task, color, seed, env)
                    for seed in SEEDS
                    for task, color in configurations
                ]
                for number, trial in enumerate(as_completed(trials), start=1):
                    row = trial.result()
                    writer.writerow(row)
                    file.flush()
                    task, color, seed, outcome, seconds, _, _ = row
                    label = f"{task} ({color} right)" if color else task
                    print(
                        f"[{number}/{len(trials)}] {label} seed {seed}: "
                        f"{outcome} ({seconds:.2f} s)",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
