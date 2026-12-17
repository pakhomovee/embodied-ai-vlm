# Track 1 20-seed benchmark

## Setup

Run on 2026-12-17 using the simulator in `final/`. Lift, Stack, and both Sort color assignments used randomized scene seeds 0–19, for 80 trials across 20 seeds. Each trial used the default simulator calibration, standard cubes, and automatic grasp selection.

The working tree started at commit `6be922c`. A concurrent edit added the optional steep-side mode during the run. Review of that diff confirmed equivalent planning and execution in the automatic mode used by every trial.

The Apple M1 Pro runner uses Chrome's SwiftShader Vulkan driver and the existing SAPIEN compatibility shim to render the front and wrist camera inputs. Each trial ran in a fresh process with the preview disabled and a 240-second timeout, with up to three trials running concurrently.

A pass requires the simulator's physics scorer to report success after the policy and one second of settling. The results distinguish scored failures, process errors, and timeouts. All three count as unsuccessful trials.

Run from the repository root. On macOS the runner requires Google Chrome in `/Applications` and `clang`.

```sh
uv run --locked --project final python final/benchmark_20_seeds/run_benchmark.py
```

The runner starts in `final/` for each trial and rewrites [results.csv](results.csv) with one row per trial, including elapsed time and simulator output.

## Results

**72 of 80 trials passed (90%).** All eight unsuccessful trials stopped with policy motion errors. There were zero scored failures and zero timeouts. Median elapsed times include process startup and rendering under concurrent execution.

| Configuration | Passed | Policy errors | Failed seeds | Median time |
| --- | ---: | ---: | --- | ---: |
| Lift | 19/20 (95%) | 1 | 19 | 9.79 s |
| Stack | 19/20 (95%) | 1 | 11 | 10.12 s |
| Sort, red right | 17/20 (85%) | 3 | 7, 10, 19 | 22.93 s |
| Sort, green right | 17/20 (85%) | 3 | 7, 10, 19 | 22.84 s |

Both Sort assignments failed on the same seeds.

| Configuration | Seed | Error |
| --- | ---: | --- |
| Lift | 19 | Lift motion did not settle |
| Stack | 11 | Approach motion did not settle |
| Sort, both assignments | 7 | Placement stalled |
| Sort, both assignments | 10 | Lift motion did not settle |
| Sort, both assignments | 19 | Approach motion did not settle |

## Lift retest

For cubes more than 2 cm farther from the arm than the loading square's center, the Lift policy now retracts toward the center as the cube clears the table, then raises it vertically. The centered path uses a 4° joint settling tolerance to accommodate measured wrist lag under load.

With the same simulator profile and scoring, Lift passed all 20 seeds, including seed 19. The table and CSV above record the original benchmark.
