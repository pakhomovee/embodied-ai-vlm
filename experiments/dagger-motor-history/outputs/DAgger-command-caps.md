# Why the policy keeps hitting the shoulder limit

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

**Paused after round 22.** The round 22 checkpoint includes the optimizer at update 27,468. The four complete blocks for round 23 contain 9,600 new decisions. Their parent hash, decision files and image sizes checked out. The incomplete fifth block has 112 readable episode caches with image files. Round 23 has had no weight updates.

## Which limits apply?

The [training configuration](../trainer/configs/training.yaml#L1) and the evaluation wrapper use the same arm limits in reported degrees per 30 Hz tick. Shoulder pan, shoulder lift, elbow, wrist flexion and wrist roll have caps of 3°, 4°, 4°, 3° and 3°. The gripper has its own controller.

The [student](../archive/parent/src/so101/trainer/parallel.py#L136) and [teacher](../archive/parent/src/so101/trainer/parallel.py#L230) both use [feasible_command](../archive/parent/src/so101/data/expert_bc.py#L110). The expert also applies a physical command limit internally, which can tighten its range under calibration. The expert observes privileged state and replans every tick. The student commits to five commands. After queued commands drain, the expert simulates ideal targets. The student's issued commands go through the [motor perturbations](../archive/parent/src/so101/trainer/motor.py#L54).

## What changed?

The first issued command and the first unshifted teacher label were within the cap for all 480,000 matched arm joint comparisons across six collections, with a tolerance of 0.001°. The table below isolates shoulder lift. Each checkpoint collected the next round's data. The starts in these collections vary.

| Actor | Expert at cap | Student at cap | First target unreachable in loss |
|---|---:|---:|---:|
| Initialized | 0.64% | 14.14% | 11.71% |
| 9 | 1.53% | 15.46% | 15.12% |
| 14 | 3.55% | 22.05% | 14.55% |
| 19 | 3.52% | 55.14% | 14.39% |
| 20 | 2.50% | 76.20% | 14.77% |
| 21 | 2.27% | 80.85% | 14.62% |

Each cap percentage uses 16,000 arm decisions. The last column excludes masked labels at arrival. On the [same 11 evaluation starts](DAgger-continuation.md), the shoulder hit its cap on 107/700 commands at round 9 and 394/700 at round 22 in the first 50 ticks. The evaluation score went from 7/11 to 1/11. The data show progressively stronger saturation even though the fraction of unreachable targets stayed near 15%.

## A recorded Lift decision

In collection 22, block 1, seed 104404033, tick 0, the delay was zero. In the policy's reported degrees, the expert wanted a change of +2.896° and the motor bias was −4.837°. Matching the expert would require +7.733°. The largest legal change was +4°. A CPU rerun of actor 21 proposed +22.45° and the saved issued command changed by +4°.

The [execution loss](../trainer/src/so101/policy/multitask.py#L163) caps the prediction, adds bias and compares it with the expert at arrival time. It excludes random jitter. Changing only this raw output to +4°, +8°, +16° or +40° gave the same arm loss of 0.03110492. The straight-through derivative was −0.00015467 in every case. Gradient descent therefore kept encouraging a larger prediction even when the resulting command could no longer change.

For collection 22 the first shoulder target lay outside the range achievable by the loss in 0/4,800 clean, 732/8,000 moderate and 1,607/3,200 stress arm decisions. Even with exact knowledge of the bias, those predictions could not match the labels within 0.001° in physical coordinates.

This is a demonstrated training issue. Its contribution to the score decline is still uncertain. A controlled test would fork from the same earlier checkpoint and replay the same data and optimizer schedule, comparing the current loss with a loss on feasible pre-bias command targets. Each step should use the same previous-command anchor and bounds as deployment. No such change has been applied to this run.

[Raw counts for all five joints](DAgger-command-caps.csv) · [CPU audit and gradient probe](../audit/command_caps.py) · [Training and evaluation record](DAgger-continuation.md)
