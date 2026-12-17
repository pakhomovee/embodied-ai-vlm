# Track 1 20-seed benchmark

**Latest Lift result: 20/20 (100%).** After the lift policy fix, seed 19 passed on the same simulator profile and scoring criteria. See [Lift retest](#lift-retest) for the policy change.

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

## Benchmark results

**72 of 80 trials passed (90%).** All eight unsuccessful trials stopped with policy motion errors. There were zero scored failures and zero timeouts. Median elapsed times include process startup and rendering under concurrent execution.

| Configuration | Original passed | Original policy errors | Original failed seeds | Original median time | After fix |
| --- | ---: | ---: | --- | ---: | --- |
| Lift | 19/20 (95%) | 1 | 19 | 9.79 s | **20/20 (100%)** |
| Stack | 19/20 (95%) | 1 | 11 | 10.12 s | **20/20 (100%)** |
| Sort, red right | 17/20 (85%) | 3 | 7, 10, 19 | 22.93 s | **18/20 (90%)** |
| Sort, green right | 17/20 (85%) | 3 | 7, 10, 19 | 22.84 s | **18/20 (90%)** |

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

The retest covered Lift seeds 0–19.

## Stack retest

The top-down grasp now uses the detected stack base pose to rank wrist rotations by lateral finger clearance. This lets the open gripper descend beside the base cube in seed 11.

Stack passed all 20 seeds with the same simulator profile and scoring. The original benchmark runs are recorded in [results.csv](results.csv).

## Sort seed 7 retest

The wrist settled 1.9° short of the first waypoint above the drop zone while holding the cube, exceeding the 1.5° tolerance. The first waypoint of Sort's shallow placement now uses a 2.5° tolerance.

Seed 7 passed with both color assignments using the same simulator profile and scoring.

## Shared top-down grasp retest

Lift, Stack, and Sort now use the front-camera image captured before wrist localization to choose a top-down wrist angle with clearance from nearby cubes. The same check runs before a top-down regrasp after staging.

All six targeted trials passed with the same simulator profile and scoring. These covered Lift seed 19, Stack seed 11, and Sort seeds 7 and 11 with both color assignments.

## Sort 20-seed retest

Both Sort color assignments used seeds 0–19, the default simulator profile, automatic grasp selection, and the original physics scoring criteria. Run from the repository root.

```sh
uv run --locked --project final python final/benchmark_20_seeds/run_sort_retest.py
```

The runner writes one row per trial, including simulator output, to [sort_retest_results.csv](sort_retest_results.csv).

**36 of 40 trials passed (90%), up from 34 of 40 (85%).** Seed 7 passed for both assignments. Seeds 10 and 19 stopped with `lift motion did not settle` for both assignments. Seed 19 previously stopped during the approach. There were no scored failures or timeouts.

## Sort motion stall retest

On seeds 10 and 19, the loaded wrist settled about 3.4° short at the first lift waypoint and 3.1–3.6° short at the high placement waypoint. Sort's top-down lift and high transfer now allow 4° of joint error. The shallow descent still requires 1.5° and can return to the last settled waypoint before releasing.

All six targeted trials passed with the original simulator profile and physics scoring. The retest covered seeds 7, 10, and 19 with both color assignments.
