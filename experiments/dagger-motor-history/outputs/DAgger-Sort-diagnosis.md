# Why the left arm missed green in Sort

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

**The approach stalled before contact.** The corrected policy placed red on all three starts. The left jaws made no loaded contact with green in 45 seconds on any start. Green moved less than 0.01 mm. On two starts the left gripper stayed open throughout the approach. On the third it first tried closing after 40 seconds.

## What DAgger commanded

| Start | Stock Sort | Closest target (mm) | Closest actual (mm) | Median tracking gap (mm) | First close |
|---|---|---:|---:|---:|---|
| 4 | Pass | 36.2 | 35.0 | 2.8 | Never |
| 36 | Pass | 19.8 | 21.8 | 2.8 | 40.47 s |
| 93 | Fail | 68.1 | 70.7 | 2.3 | Never |

Closest distances use the left grasp center and initial green cube center over the full episode. The target comes from forward kinematics of DAgger’s limited commands before correction. The tracking gap compares each measured grasp center to the target from four ticks earlier during the first three seconds after the left jaw opened past 43%. The closest distances can occur at different times.

## Two controlled checks

On the two starts where stock Sort succeeded, replaying those stock commands through both learned motors with correction still grasped green **2/2**. Only one recorded sequence completed Sort during replay. Replanning changed which commands were issued.

To isolate the left correction, I kept the right arm on learned motors with correction. I replaced only the left arm’s learned response with a four-tick delay through the same physics engine. I then toggled its correction. Both conditions used the same initial states, actor seed and gripper logic.

| Start | Left correction off, Sort pass time | Left correction on, first 13 s | Height change at first close in fixed replay | Green grasp in fixed replay |
|---|---:|---|---:|---|
| 4 | 10.33 s | No grasp | +7.7 mm | Yes |
| 36 | 8.93 s | No grasp | +5.1 mm | Yes |

For the fixed replay I took each successful delayed-arm trajectory, added the left correction and disabled replanning. The right commands and both gripper commands stayed identical. The left grasp center rose 5–8 mm at the original closing time. Both replays still grasped green. With replanning, neither closed during the same 13-second window.

## Interpretation

The correction can cancel ordinary tracking deviations the policy learned to work with. A small change in the approach can alter later predictions and prevent closure. The tests do not separate camera feedback from joint feedback or establish a hardware failure cause. Start 93 failed even on stock, so it was excluded from the controlled comparison.

For the next test, compensate only the deviation from expected nominal tracking. Learn the nominal response on original simulator traces and validate on fresh starts without task-specific thresholds.

## Reproduction details

Frozen round 82, ensemble seed 9000000, five-command replanning, Phase 3b station 8490 with wrist fit, 30 Hz commands and 240 Hz physics. Original joint traces replayed exactly. Forward kinematics matched simulated grasp positions to within 0.001 mm. The 10-second diagnostic for start 4 was extended to verify the dwell time, with the first 300 steps identical.
