# Lift and Stack joint calibration benchmark

## Setup

Run from the repository root.

```sh
uv run --project final --locked python final/benchmark_joint_calibration/run_benchmark.py
```

The headless simulator runs Lift and Stack with the default calibration profile and automatic grasp selection. At each level, it runs four trials per task with a fresh seed for every rollout. Each trial seed generates independent seeds for scene randomization and calibration noise.

The noise level is a per-joint bound in degrees. Each of the right arm's five position joints receives an independent uniform offset between the negative and positive bound. The offsets stay fixed throughout the rollout and affect joint readings and drive targets through the simulator's calibration model. The gripper and camera calibration stay at their defaults.

The sweep starts at 0° and doubles from 1° until all eight rollouts at a level fail. Scorer failures, unavailable targets or plans, and stalled policy motions count as rollout failures. Simulator errors and timeouts interrupt the sweep.

## Results

The runner writes trial seeds, scene seeds, realized offsets, outcomes, and simulator logs to `final/benchmark_joint_calibration/results.csv`.

| Noise bound per joint | Lift passes | Stack passes |
|---:|---:|---:|
| 0° | 4/4 | 4/4 |
| 1° | 4/4 | 4/4 |
| 2° | 2/4 | 1/4 |
| 4° | 3/4 | 4/4 |
| 8° | 0/4 | 0/4 |

The run stopped at ±8° per joint, the first tested level with eight failures. All 40 trials completed without simulator errors or timeouts. Each level used different scenes and offset draws, so the pass rates can vary between adjacent levels.
