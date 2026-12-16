"""Benchmark fixed random seeds in isolated processes from the repository root."""
import csv
import json
import subprocess
import sys
import time

CASES = [("lift", "red"), ("stack", "red"), ("sort", "red"), ("sort", "green")]
SEEDS = range(10)
OUTPUT = "final/track1_benchmark.csv"
CHILD = r'''
import contextlib, io, json, sys
sys.path.insert(0, "final")
from simulation import simulate
output = io.StringIO()
try:
    with contextlib.redirect_stdout(output):
        passed = simulate(sys.argv[1], color=sys.argv[2], seed=int(sys.argv[3]), display=False)
    result = "pass" if passed else "fail"
    detail = output.getvalue().strip().replace("\n", " | ")
except Exception as exc:
    result = "error"
    detail = f"{type(exc).__name__}: {exc}"
print("BENCHMARK_RESULT=" + json.dumps([result, detail]), flush=True)
'''

with open(OUTPUT, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["task", "right_color", "seed", "result", "seconds", "detail"])
    for task, color in CASES:
        for seed in SEEDS:
            start = time.monotonic()
            try:
                child = subprocess.run([sys.executable, "-c", CHILD, task, color, str(seed)], capture_output=True, text=True, timeout=120)
                lines = [line for line in child.stdout.splitlines() if line.startswith("BENCHMARK_RESULT=")]
                result, detail = json.loads(lines[-1].split("=", 1)[1]) if lines else ("error", f"Process exited {child.returncode}: {child.stderr[-500:]}")
            except subprocess.TimeoutExpired:
                result, detail = "timeout", "Trial exceeded 120 seconds"
            elapsed = round(time.monotonic() - start, 2)
            writer.writerow([task, color, seed, result, elapsed, detail])
            file.flush()
            print(task, color, seed, result, elapsed, flush=True)
