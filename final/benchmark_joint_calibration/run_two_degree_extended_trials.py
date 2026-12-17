"""Run ten fresh Lift and Stack trials per task at ±2° joint calibration error."""

from pathlib import Path

from run_benchmark import main

OUTPUT = Path(__file__).resolve().with_name("two_degree_extended_results.csv")

if __name__ == "__main__":
    raise SystemExit(main(levels=(2,), first_seed=1048, output=OUTPUT, trials_per_task=10))
