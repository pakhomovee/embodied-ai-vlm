# Multitask expert data

The [generator](../../scripts/generate_multitask_bc.py) records every 30 Hz decision from the binary-gripper experts. It stores successful demonstrations only. Each task gets 1,000 training episodes by default. No DAgger sampling or holdout split is applied. The [policy design](../policy/multitask.md) specifies how to form histories and chunks from these recordings.

```bash
python scripts/generate_multitask_bc.py dataset/sim/multitask-bc-dr --workers 12 --profile sim2real
```

Use a single generator for a directory. With the same code and settings, rerunning skips completed files after verifying RGB checksums. The run writes a resolved `recipe.json`, a rolling `progress.jsonl` and, on completion, a sorted `manifest.json`. The seed ranges start at 4,000,000 for Lift, 4,100,000 for Stack and 4,200,000 for Sort. Each retry adds 10,000 to the seed. Each row records rejected seeds and reasons. Reserve separate seeds for validation.

## Episode randomization

Independent shuffled assignments per task give 25% nominal joints and 25% default visuals. Remaining calibrations use the design's scale and offset ranges per joint and arm before homing. The teacher plans in physical degrees. The recorder limits the physical command to be feasible in reported units as well, steps the simulator with that command, and saves both versions. The row counts changes in `limited_steps`. Do not apply the stored transform twice.

New generation defaults to the [sim2real profile](../policy/multitask.md#domain-randomization-profiles) with 3× joint calibration, randomized cameras, light, materials, physics and control. Range version 3 uses a left-side mount on both grippers with ±5 mm and ±10° per wrist mount component. Existing recordings retain their original viewpoints and physics. The original version-1 dataset uses the legacy profile. Keep the two recipes in separate directories.

Version 2 records the resolved domain parameters in each metadata row. Subtract `joint_noise` from the five sensed angles before checking the affine calibration. Apply the recorded gripper feedback bias to physical jaw readings. `initial_command` is the feasible console target used for the first slew limit. `executed_actions` contains the physical commands reaching the motor after any delay.

## Reading a demonstration

```python
from so101.data.read_expert_bc import load_episode

row, arrays = load_episode("dataset/sim/multitask-bc-01/sort/0000.npz")
print(row["arms"], row["views"], row["objects"], arrays["rgb"].shape)
```

Use `images=False` to skip RGB decompression. The file contains zlib-compressed uint8 temporal differences in `delta`. The reader returns RGB in time, view, channel, height, width order at 144 × 192. Use the axis names in the row. Sort orders arms left then right. Single-arm tasks use right only.

| Array | Meaning at time t |
|---|---|
| `states`, `actions` | Reported pre-command measurements and issued targets, shaped [time, arm, 6]. Five angles in degrees followed by jaw percent. |
| `close_intents`, `previous_close` | Current binary target and causal previous decision per arm. Reset history starts OPEN. |
| `phases` | Expert phase for the command at t, per arm. |
| `centers_m`, `grasp` | Pre-command collision centers [time, object, 3] and opposing-jaw grasp [time, arm, object]. |
| `xy`, `visible`, `visible_pixels` | Normalized projected centers [time, view, object, 2], visibility mask and rendered instance counts. A valid center is in frame with at least three object pixels on the training grid. |
| `camera_to_world` | Per-view 4 × 4 pose in simulator axes, including mount offsets. Front projections include lens distortion. |
| `a`, `b`, `physical_states`, `physical_actions` | Episode calibration [arm, 5] and physical readings and targets for replay and auditing. |

Keep privileged geometry, calibration, teacher phase and current intent out of the policy input. Use the current bit as the gripper label. Pad missing history with the first observation and mask future labels beyond the end of each episode.
