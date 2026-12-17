# Lift and Stack top-camera position benchmark

## Setup

Run from the repository root.

```sh
uv run --project final --locked python final/benchmark_top_camera/run_benchmark.py
```

The simulator uses the default calibration profile and automatic grasp selection.
The benchmark runs four trials per task at 0, ±10, ±25, and ±50 mm.
Every rollout has a fresh seed, with separate random streams for the scene and
camera offsets. These runs sample different scenes at each level, so the pass
counts also reflect scene variation.

The noise bound applies independently to world X, Y, and Z. Each axis gets a
uniformly sampled offset that stays fixed throughout the rollout. The simulator
adds the shift to the front/top camera translation used to interpret images.
The rendered camera pose, camera orientation, wrist camera, and joint calibration
stay at their defaults.

A pass requires the task's simulator scorer to report success after settling.
Unavailable targets and stalled motions count as rollout failures. A simulator
error or timeout interrupts the sweep and is recorded separately.

## Results

[Raw trial data](results.csv) includes the seed, scene seed, realized world XYZ
offsets in millimeters, outcome, and simulator log for each rollout.

| Position error bound per axis | Lift passes | Stack passes |
|---|---:|---:|
| 0 mm | 4/4 | 4/4 |
| ±10 mm | 4/4 | 4/4 |
| ±25 mm | 4/4 | 3/4 |

Stack trial 2023 (scene seed 1627866666) failed at ±25 mm with an XYZ offset of [-22.28, +23.42, -13.66] mm. The wrist camera could not confirm the green cube.

The 24 completed trials used the same policy snapshot. The sweep stopped after ±25 mm, before any ±50 mm trials completed.
