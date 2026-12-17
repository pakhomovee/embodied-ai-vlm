"""Run ten fresh Lift and Stack trials per task at ±3° joint calibration error."""

from pathlib import Path

from run_benchmark import main

OUTPUT = Path(__file__).resolve().with_name("three_degree_results.csv")

if __name__ == "__main__":
    raise SystemExit(main(levels=(3,), first_seed=1068, output=OUTPUT, trials_per_task=10))
