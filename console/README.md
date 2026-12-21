# SO-101 calibration at the console boundary

[Choose a team policy and calibrate through the TA console](team/README.md).


## MT-06 hypothesis B submission

The [v2 submission](mt06_b/dummy_eval.py) implements the [TA calibration](../wiki/calibration_info.md) with the round 76 ensemble. See the [package instructions](mt06_b/README.md) for the normalized Lift profile, degree mode and portable ZIP. The original course probe below is a separate baseline.

From the repository root, set `TA_V2_SCRIPTS` to the extracted v2 console's scripts directory. The offline unit tests use PyYAML. The recorded comparison also needs DuckDB and the local real LeRobot archive. It checks eleven observations per task through the TA policy loader in both unit modes. Leave `MT06_LIFT_PROFILE` unset for this archive.

```sh
export TA_V2_SCRIPTS=/path/to/robot_console/scripts
python -m unittest discover -s tests -p test_mt06_b_adapter.py
python console/mt06_b/check.py "$TA_V2_SCRIPTS/.."
python console/mt06_b/build.py
```

## Original degree interface

The [course console](../guidance/track1_robot_console/) at Git revision `5895142` expects **absolute degrees for five joints and percent opening for the jaw**. The first five recorded TA state channels instead use a normalized scale. Keep that conversion in the archive reader. Applying it to live degree observations would change the pose twice.

## Reproduce offline

Run from the repository root with Python 3.12 and the Git history available. On this Mac the existing environments and cached PyAV 19.0.2 worked offline.

```sh
scripts/h0/.venv/bin/python console/audit.py
PYTHONPATH="$HOME/.cache/uv/archive-v0/_ipBOIFRM2xI2c5Q" .venv/bin/python console/check_lift.py
```

For a fresh environment with package registry access, use the following dependency sets.

```sh
uv run --no-project --with numpy --with duckdb python console/audit.py
uv run --no-project --with numpy --with av --with opencv-python-headless python console/check_lift.py
```

The audit uses the real LeRobot archive in `dataset/lerobot-v3/real` and, when present, the home records in `output/mt01-wrist/manual-check`. The Lift check reads the original console scripts from Git into a temporary directory, bypassing local edits. It uses the supplied videos, virtual followers and an echo policy. This tests the observation and action interface. Video playback is independent of the commands, so it cannot evaluate a grasp.

## What the encoders establish

Joint order is pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper. Sort concatenates left then right. Lift and Stack use right only.

| Channel | Home right ticks | TA paired right ticks | TA paired left ticks |
|---|---:|---:|---:|
| shoulder_pan | 803–3500 | 724–3312 | 688–3261 |
| shoulder_lift | 875–3257 | 825–3217 | 818–3200 |
| elbow_flex | 772–2969 | 870–3108 | 853–3055 |
| wrist_flex | 872–3206 | 855–3249 | 889–3269 |
| wrist_roll | 0–4095 | 155–3988 | 112–3979 |
| gripper | 2057–3400 | 1581–3410 | 1613–3386 |

**Home.** The [guided sweeps](../experiments/mt01-manual-check.md#installed-home-profile) preserved homing offsets. The minima and maxima of 12,554 samples reproduce five installed limits. Roll covered only 1002–2572 ticks. Its retained 0–4095 range defines a midpoint without establishing mechanical travel. The [saved readback](../wiki/hardware/home-right.json) uses position ticks that already include homing. For stored limits L and H, degrees equal `(tick − (L + H)/2) × 360/4095`. Keep half ticks. Jaw opening equals `100 × (tick − L)/(H − L)`. Equal percentages need not give equal gaps or grip forces.

**TA.** The [paired profiles](../guidance/track1_details/track1_reference_scripts/calibration/robot_joints/) give the limits above. With span S = H − L, a recorded angle channel n converts to `n × S × 360/(200 × 4095)` degrees. Jaw percent passes through. Reconstructing integer ticks and re-encoding reproduced every float32 state across 67,343 rows in 250 episodes. This checks spans, not absolute physical zeros. The standalone left profile differs. Recorded actions have a different quantization grid, so this test establishes no action conversion.

## Reset values are ambiguous

The original console passes its constants straight through in degree mode. They match normalized first-frame means rounded to two decimals. The check confirms the first row reaches the policy unchanged. The second row comes from converting the original 50 Lift starts before averaging.

| Lift right | Pan | Lift | Elbow | Flex | Roll | Jaw % |
|---|---:|---:|---:|---:|---:|---:|
| Console reset | 8.16 | −89.46 | 88.48 | 71.62 | 7.98 | 22.41 |
| Recorded mean in degrees | 9.29 | −94.06 | 87.04 | 75.37 | 13.44 | 22.41 |
| Prior home policy start | 8.72 | −92.23 | 85.21 | 67.30 | 7.87 | 22.37 |

Stack and both Sort arms show the same pattern. Preserve the course reset for compatibility tests. A demo mean is a separate experimental starting pose. Neither establishes the actual lab starting pose.

## Which corrections belong where

* **Home Lift only.** The [side photos and board fit](../configs/mt01_home_angles.json) gave +6.341°, −4.3°, −5.1°, −0.8° on the first four axes. The [later table alignment](../configs/mt01_home_wrist.json) added 2° to pan. The prior corrected runner therefore added [8.341, −4.3, −5.1, −0.8, 0, 0] to home feedback and subtracted it from absolute policy targets and the policy start above. The [iPhone projection](../configs/mt01_home_front.json) and wrist image remap were separate home experiments. These fits are specific to the measured setup.
* **TA replay only.** The [video analysis](../experiments/ta-replay-alignment.md) used tape, cube silhouettes, jaw landmarks and closure timing. The later [ta_fixed profile](../configs/setup/ta_fixed.yaml) jointly adjusts modeled joint zeros, base positions and camera projection. For example, the right elbow adjustment is −10.91° and the base X shift is −12.03 mm. Several fitted quantities can compensate for one another. Keep these inside the simulator. The [jaw model](../wiki/simulation/ta-calibration.md) also fits travel and response from observations. None of these are new servo register measurements.
* **New policy integration.** Start with the unmodified degree/percent interface. Keep any checkpoint-specific preprocessing inside the policy wrapper. Test home corrections separately, including the inverse on every row of an action chunk. The original adapter queues those rows before asking for another observation. The [earlier replay results](../experiments/ta-replay-alignment.md) measure demonstration tracking, not autonomous policy success.

[Joint reliability study and camera calibration history](reliability.md) · [Numerical results](estimates.md)
