"""Measure throughput with three full training rounds on an HPC compute node."""
import importlib.util
import os
from pathlib import Path

from training import Config, run

HERE = Path.cwd()
WORK = Path("/work/ullmann4/embodied-ai-vlm")
ROUNDS = 3

if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("experiment", HERE / "train.py")
    experiment = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(experiment)
    out = WORK / HERE.name / "benchmarks" / os.environ["SLURM_JOB_ID"]
    print(f"Benchmark output {out}", flush=True)
    run(Config(out, rounds=ROUNDS), experiment.GoalPolicy)
