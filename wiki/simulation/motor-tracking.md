# Calibrated TA command tracking

For new TA console integrations see the [physical drive](physical-drive.md) and [π0.5 interface guide](ta-policy-interface.md).

Use `SimDriver(env, profile="tracking")` for synchronous simulation of the TA followers. The new profile reduced mean absolute joint error from **0.608° to 0.257°** across 24 test recordings. Every recording improved. Near the starting cube, the estimated grasp point RMS error fell from **4.50 to 2.07 mm**. These are command replay results. They do not establish policy performance on hardware.

The baseline is the [previous learned drive](motor-response.md) at commit `8faff1a`. Both use `station_8490` with the [Phase 3b wrist calibration](wrist-lens.md). Calling `SimDriver(env)` selects that earlier drive. Plain `env.step` keeps the project's original controller. Only the new profile changes physical settings.

## Run a recording

Use Python 3.12 and the project's [graphics setup](../../README.md#simulation-smoke-test). SAPIEN initializes its renderer even if images are off. Put the TA LeRobot parquet files at `dataset/lerobot-v3/real/{lift,stack,sort}/data/*/*.parquet`. Video, a policy checkpoint and a connected arm are unnecessary. From the repository root run

```sh
uv run --locked --extra policy --extra lerobot-data python -m scripts.replay_motor_response --profile tracking --task stack --episode 25
```

For a policy, construct a driver once after each reset and initial placement. Use its `step` for the entire episode. A one-step hold illustrates the interface.

```python
import numpy as np
from scripts.replay_ta_fixed import replay_env
from so101.simulator.motor_response import SimDriver

env = replay_env("sort", None, "station_8490", wrist_fit=True)
try:
    obs, _ = env.reset(seed=42)
    driver = SimDriver(env, profile="tracking")
    target = np.concatenate(list(obs["state"].values()))
    obs, reward, terminated, truncated, info = driver.step(target)
finally:
    env.close()
```

Give five **absolute angles in degrees** and one **absolute jaw opening in percent** per arm. Sort takes the left six then the right six. Lift and Stack take the right six. Convert normalized TA commands once with `so101.actuator.ta.demo_degrees`. The observation reports the physical articulation. `info["applied_action"]` describes the motor setpoint. Keep those distinct when anchoring relative targets.

## What drives the robot

1. The first real joint sample initializes the arm. The scene uses the existing estimate of the initial cube positions and yaw. No subsequent recorded position enters the controller.
2. Two small recurrent networks predict the next five arm angles as a correction to the command three requests back. Inputs include recent command changes, arm identity, joint orientation and direction reversal history at five backlash scales. The first reading pads missing command history. The motor model has no access to the episode ID, time index, images, objects, reward or task success.
3. The jaw receives a one-command delay and a 0.7 percentage point deadband with memory. Its physical drive stays force limited, so contact can stop closure. Damping is 0.72 times the previous value.
4. For each 30 Hz command the arm follows interpolated positions and velocities over eight 240 Hz PhysX ticks. The five arm drives use stiffness 200, damping 4, armature 0.005, the original force limits and passive force compensation. Position iterations increase from 10 to 16. Shoulder lift gains 4.5° at the lower stop and wrist flex gains 8° at the upper stop, consistent with training readings beyond the previous limits. These effective settings apply to simulation only.
5. PhysX advances every link, including during contact. The driver never assigns joint positions after reset. The existing scoring, geometry, friction, camera calibration and placement stay fixed. The simulated gripper can miss a cube, slip, or drop it.

The [training script](../../scripts/fit_motor_tracking.py) used 40 Lift, 80 Stack and 80 Sort demonstrations, giving 280 arm sequences and 80,599 arm transitions. It fits position and frame-to-frame motion errors with seeds 183 and 316, 3,200 updates each. The jaw delay was investigated using unloaded openings. Model and drive selection used 24 validation recordings. The 24 test recordings were held out for this actuator study, although earlier policy work had used them. The [split](../../experiments/records/motor-tracking-split.json) also lists two stationary recordings excluded before this study.

## Trajectory results

Each cell for the two profiles gives previous → tracking. All means weight recordings equally. One Sort episode contributes one value averaged over its two arms. The primary measure is absolute error across the five arm joints. The jaw uses percentage points.

| Test recordings | Arm MAE, ° | Jaw MAE, pp | Whole path RMS, mm | Near cube RMS, mm | Success |
|---|---:|---:|---:|---:|---:|
| Lift, 5 | 0.552 → 0.161 | 1.097 → 0.752 | 5.09 → 1.64 | 4.61 → 1.64 | 4 → 5 |
| Stack, 9 | 0.451 → 0.202 | 0.799 → 0.534 | 4.18 → 2.51 | 3.16 → 2.17 | 9 → 8 |
| Sort, 10 | 0.778 → 0.355 | 0.874 → 0.842 | 7.08 → 5.83 | 5.66 → 2.20 | 6 → 5 |
| **All 24** | **0.608 → 0.257** | **0.892 → 0.708** | **5.58 → 3.71** | **4.50 → 2.07** | **19 → 18** |

- **Alignment.** The benchmark compares each command at frame i with the measured state at frame i+1. It covers 6,913 intervals per profile without retiming. A scored replay stops on the original terminal condition. A separate unscored pass continues to the recording end. It verifies the first event and tick and checks exact joint equality through every shared complete control step. Over just the 6,085 intervals before either profile ends, arm MAE fell from 0.553° to 0.245°.
- **Position.** The simulator reports the physical gripper link plus the project's grasp offset. The real reference uses forward kinematics on TA encoders with the same calibration. Independent real Cartesian tracking was unavailable. The near-cube subset comprises 1,319 arm samples where this reference is within 40 mm of the initial cube center, red for the right arm and green for the left. Whole-path RMS improved on 21 recordings, near-cube RMS on 22 and jaw error on 16.
- **Source of error.** Arm setpoint MAE against the recorded joints fell from 0.253° to 0.157°. The physical arm's MAE against the setpoint fell from 0.491° to 0.164°. The errors can cancel, so their absolute values do not add. At 1,516 arm samples where both simulators reported holding the corresponding cube before either trial ended, mean wrist flex error fell from 2.28° to 0.16°. The grasp flags come from simulation.
- **Uncertainty.** The paired 95% interval for the change in arm MAE is −0.394° to −0.308°. The success difference spans −16.7 to +8.3 percentage points. The [paired results](../../experiments/records/motor-tracking-paired.csv) resample complete episodes within each task 10,000 times. The small sample does not establish a change in success probability.
- **Other splits.** Validation arm MAE fell from 0.593° to 0.267° and success went from 19 to 20 of 24. The 200 training replays averaged 0.554° and 0.203°. They serve as a consistency check only.

[Summary](../../experiments/records/motor-tracking-summary.csv) · [Individual recordings](../../experiments/records/motor-tracking-episodes.csv)

## Limits and alternatives

On validation, a diagnostic that overwrote arm positions after every physics tick using the **same new network** reached 0.184° arm MAE. Jaw error increased to 1.135 percentage points, near-cube RMS to 2.34 mm and only 16 of 24 trials succeeded. The physical version preserves contact response and gives better jaw and near-cube accuracy. The original model with a simple direct overwrite and the previous mechanics reached 5 of 24. This is specific to those implementations.

The largest remaining discrepancy occurs when the left Sort arm folds back toward its base. The modeled camera housing and shoulder intersect at many recorded angles. For the left arm with recorded shoulder lift below −65°, test grasp point RMS averaged 10.13 mm. For the rest of that arm's trajectory it averaged 1.99 mm. This threshold is for analysis only. Self-contact remains enabled. Changing the encoder zeros and base transform reduced interference but moved the working grasp point. An independent housing or link measurement would help resolve this [geometry ambiguity](independent.md).

Outcomes changed in three test trials. Lift 0 held the cube with the new drive. In Stack 68 the release was farther off center and the stack toppled. In Sort 93 the right hand lost the red cube. Even small differences in placement, finger shape and contact can affect task success. This profile estimates follower behavior under demonstration-like inputs. Its accuracy for large unobserved collisions or unusual policy commands remains uncertain.

## Reproduce

Choose a fresh output directory. For both held-out splits run

```sh
uv run --locked --extra policy --extra lerobot-data python -m scripts.benchmark_motor_tracking --split val --traces --out runs/ta-drive
uv run --locked --extra policy --extra lerobot-data python -m scripts.benchmark_motor_tracking --split test --traces --out runs/ta-drive
uv run --locked python -m scripts.report_motor_tracking runs/ta-drive --split both
```

The summary, per-recording table and paired intervals appear in `runs/ta-drive/report-both/`. Use `--task stack --episode 68` on the test benchmark for a single recording. The report expects a complete split. For a check without any TA data, or to refit a separate weights file with data, use the respective command below.

```sh
uv run --locked --extra policy python -m unittest discover -s tests -p 'test_motor*.py' -v
uv run --locked --extra policy --extra lerobot-data python -m scripts.fit_motor_tracking --output runs/reproduction/tracking.npz
```

The released [weights](../../src/so101/simulator/motor_tracking.npz) have SHA-256 `c0dd9765a54d2c90631f9d2ed7f3dfdea92331dbccbad44631ddda4b16f34131`. Refitting reproduced this file byte for byte on the local CUDA setup. Other software versions or hardware can change floating-point results.
