"""Rerun both Track 1 Sort assignments across the benchmark seeds."""

from run_benchmark import OUTPUT, main


if __name__ == "__main__":
    main((("sort", "red"), ("sort", "green")), OUTPUT / "sort_retest_results.csv")
