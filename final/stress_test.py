"""Run lift and stack under small joint and top camera calibration errors."""
import csv
import json
import subprocess
import sys
import time

# Deterministic combinations: joint offsets are residual errors in degrees;
# camera deltas shift the assumed top/front camera in world-frame millimetres.
CASES = [
    ("nominal", [0, 0, 0, 0, 0], [0, 0, 0]),
    ("joint_positive", [1, -1, 1, -1, 1], [0, 0, 0]),
    ("joint_negative", [-1, 1, -1, 1, -1], [0, 0, 0]),
    ("camera_xy", [0, 0, 0, 0, 0], [10, -10, 5]),
    ("camera_z", [0, 0, 0, 0, 0], [-10, 10, -5]),
    ("combined", [1, -1, 1, -1, 1], [10, -10, 5]),
]
TASKS = [("lift", 0), ("stack", 75)]
OUTPUT = "final/stress_test.csv"
CHILD = r'''
import contextlib, io, json, sys
import numpy as np
sys.path.insert(0, "final")
from simulation import Simulation
from tasks import run
task, seed = sys.argv[1], int(sys.argv[2])
joints = np.array(json.loads(sys.argv[3]), dtype=float)
camera = np.array(json.loads(sys.argv[4]), dtype=float)
io_obj = Simulation(task, "default", "red", seed, display=False)
io_obj.bias["right"] += joints
io_obj.front_delta = camera
try:
    with contextlib.redirect_stdout(io.StringIO()):
        run(io_obj, task, "red", "auto")
        for _ in range(io_obj.hz):
            io_obj.step("right")
    print("STRESS_RESULT=" + json.dumps([io_obj.reason == "success", io_obj.reason, io_obj.metrics]))
finally:
    io_obj.env.close()
'''

with open(OUTPUT, "w", newline="") as file:
    writer = csv.writer(file)
    writer.writerow(["task", "case", "seed", "result", "seconds", "detail"])
    for task, seed in TASKS:
        for name, joints, camera in CASES:
            start = time.monotonic()
            try:
                child = subprocess.run(
                    [sys.executable, "-c", CHILD, task, str(seed), json.dumps(joints), json.dumps(camera)],
                    capture_output=True, text=True, timeout=120,
                )
                lines = [line for line in child.stdout.splitlines() if line.startswith("STRESS_RESULT=")]
                result, detail = ("pass" if json.loads(lines[-1].split("=", 1)[1])[0] else "fail",
                                  lines[-1].split("=", 1)[1]) if lines else ("error", child.stderr[-500:])
            except subprocess.TimeoutExpired:
                result, detail = "timeout", "Trial exceeded 120 seconds"
            elapsed = round(time.monotonic() - start, 2)
            writer.writerow([task, name, seed, result, elapsed, detail])
            file.flush()
            print(task, name, result, elapsed, flush=True)
