"""Benchmark fixed random seeds; run from the repository root."""
import contextlib
import csv
import io
import time
import traceback
from simulation import simulate

CASES = [("lift", "red"), ("stack", "red"), ("sort", "red"), ("sort", "green")]
SEEDS = range(10)
OUTPUT = "final/track1_benchmark.csv"

with open(OUTPUT, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["task", "right_color", "seed", "result", "seconds", "detail"])
    file.flush()
    for task, color in CASES:
        for seed in SEEDS:
            start = time.monotonic()
            output = io.StringIO()
            try:
                with contextlib.redirect_stdout(output):
                    passed = simulate(task, color=color, seed=seed, display=False)
                result = "pass" if passed else "fail"
                detail = output.getvalue().strip().replace("\n", " | ")
            except Exception as exc:
                result = "error"
                detail = f"{type(exc).__name__}: {exc}"
            elapsed = round(time.monotonic() - start, 2)
            writer.writerow([task, color, seed, result, elapsed, detail])
            file.flush()
            print(task, color, seed, result, elapsed, flush=True)
