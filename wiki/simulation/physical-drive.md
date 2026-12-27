# Calibrated physical drive for SO-101

For the three-task π0.5 policy start with [the TA interface guide](ta-policy-interface.md). Use **`make_physical_env(task)`** for a new scene. For an existing `station_8490` scene with `wrist_fit`, call `prepare_station(env)` once before the first reset. Both paths use the same [calibrated servos](../../src/so101/simulator/motor_physics.py), [parameters](../../src/so101/simulator/motor_physics.json) and [contact geometry](../../src/so101/simulator/motor_contact.py).

```python
import numpy as np
from so101.simulator.motor_physics import make_physical_env

env = make_physical_env("sort")
try:
    observation, info = env.reset(seed=0)
    # One hold command in simulator units, left followed by right.
    target = np.concatenate([observation["state"][s + "_arm"] for s in env.arms])
    observation, reward, terminated, truncated, info = env.step(target)
finally:
    env.close()
```

## What advances the scene

A command is an absolute encoder target, five angles in degrees plus jaw opening in percent per arm. The simulator advances at 30 Hz with eight PhysX steps per command. The analytic servo models friction, drag, compliance and loading. It computes references for finite-torque drives. PhysX resolves link motion, gripper contact, cube motion and release. After reset, the drive never writes joint positions or assigns the object pose. It has no learned trajectory predictor or grasp script.

The profile also applies fixed mount and lens corrections, collision geometry, jaw pad compliance, a cube edge bevel and calibrated material properties. These settings are opt-in. The [tracking](motor-tracking.md) and [response](motor-response.md) profiles remain available for reproducing earlier experiments. Explicitly select `physical` in recording tools.

## Replay TA motor targets

Use the Python 3.12 environment from the [interface guide](ta-policy-interface.md#try-it-from-the-repository-root). For this check only the project and `lerobot-data` dependencies are required. The source files belong under `dataset/lerobot-v3/real/{lift,stack,sort}/data/*/*.parquet`.

```sh
.venv/bin/python -m scripts.replay_motor_response --task stack --episode 25 --profile physical
.venv/bin/python -m scripts.benchmark_motor_tracking --split val --profiles physical --out runs/physical-val
```

Choose a new output folder for a repeat run. The first recorded state initializes the followers. The [replay](../../scripts/replay_motor_response.py) applies each recorded `action[i]` to produce the next simulated reading. Subsequent recorded joint states serve as evaluation references. The benchmark scores normal episodes and separately measures the full recording to cover motion after a success. The policy wrapper and its per-command rate cap do not run during this command replay.

## What the calibration reproduces

The [validation split](../../experiments/records/motor-tracking-split.json) has 24 recorded starts. Calibration used the training recordings and development used validation results. Treat these numbers as simulator checks. They do not measure autonomous policy success or real-robot generalization.

| Validation measure | Previous tracking | Physical |
|---|---:|---:|
| TA commands, Lift | 5/5 | 4/5 |
| TA commands, Stack | 7/10 | 9/10 |
| TA commands, Sort | 8/9 | 9/9 |
| Total | 20/24 | 22/24 |
| Arm mean absolute error | 0.267° | 0.188° |
| Jaw mean absolute error | 0.729 percentage points | 0.224 percentage points |
| Grasp center RMS distance | 3.87 mm | 2.00 mm |
| Grasp center RMS near the starting cube | 2.20 mm | 1.67 mm |

The distance rows average per-episode RMS values over recorded encoder trajectories transformed by forward kinematics. They depend on mount calibration. Using the original reference geometry instead gives 4.05 mm for the physical profile. Small command or rounding differences can affect contact outcomes. The two failed TA replays were Lift 1 and Stack 64.

The physical drive matched 32 of 32 annotated holding intervals, with one additional unannotated hold. Release and landing remain less accurate. In Sort the projected final cube center differed from the video estimates by a mean 19.4 mm over 18 visible endpoints. A successful placement in the target region can still have this much position error.

See the [summary](../../experiments/records/motor-physical-val-summary.csv), [per-episode results](../../experiments/records/motor-physical-val-episodes.csv) and [contact and video checks](../../experiments/records/motor-physical-val-contacts.csv).
