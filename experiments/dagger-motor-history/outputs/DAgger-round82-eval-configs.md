# Round 82 evaluation settings

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

The [paired test](../audit/diagnostics/round82/test.py) isolates the extra MT-06 joint offsets. Each pair uses the same recorded start, gripper controller, physical simulator, and sequence of ensemble members. The earlier zero scores also involved other changes.

| Evaluation | Motor simulation | Policy | Extra offsets | Gripper | Arm step cap |
|---|---|---|---|---|---|
| 0/24 | Phase 3b with learned response | Released ensemble | Fixed B | BinaryGripper | On |
| [0/11](DAgger-online-motor-correction.md) | Phase 3b with learned response | Actor 0 | Fixed B | BinaryGripper | On |
| [0/11 at initialization](DAgger-canonical.md) | Physical servos | Actor 0 | Fixed B | BinaryGripper | On |
| [Round 82 unwrapped](DAgger-round82-offsets.csv) | Physical servos | Released ensemble | Off | CalibratedGripper | Off |
| [Round 82 wrapped](DAgger-round82-offsets.csv) | Physical servos | Released ensemble | Fixed B | CalibratedGripper | Off |
| [Previous DAgger evaluation](DAgger-capped-expert.md) | Physical servos | Single trained actor | Fixed B | BinaryGripper | Off |
| [Canonical round 0](../spec.md#canonical-evaluation-results) | Physical servos | Checkpoint 82 actor 0 | Off | CalibratedGripper | Off |
| [Canonical DAgger evaluation](DAgger-canonical.md) | Physical servos | Single trained actor | Off | CalibratedGripper | Off |

The earliest test allowed 45 seconds on each of 24 starts. The 11-start comparisons use Lift 0, 13, 16, 28, 35 for 10 seconds, Stack 22, 37, 75 for 13 seconds, and Sort 4, 36, 93 for 45 seconds. The physical simulator uses commit `256cc90`, station 8490, fitted wrist cameras and `ta-rgb-v1`. All rows use 30 Hz control, five actions per plan, absolute joint limits and no external motor correction.

The ensemble chooses one of three actors per plan with episode seed 9000000 and switch seed 42. The [physical initialization test](../archive/parent/scripts/validate_physical.py) checked actor 0 against the original network on 12,600 action values. The [canonical evaluator](../trainer/scripts/validate_physical.py) uses follower angles directly and the training gripper across all rounds.

- **Fixed B** adds offsets to the measured arm angles and subtracts them from the commanded targets. For example, the right elbow reading shifts by −10.91°. Unwrapped uses the follower readings directly. Internal physical calibration remains enabled in both.
- **BinaryGripper** commands 46 follower points for open, normally closes by 3 points per tick and regulates its hold between 17 and 24 points. **CalibratedGripper** uses 48% open and 10% closed in mechanical travel, moving by 10 percentage points per tick toward the requested opening.
- The old arm step caps in joint order were 3°, 4°, 4°, 3° and 3°. The [trace check](../audit/diagnostics/round82/check.py) counts commands above those limits and verifies the gripper targets, initial states and ensemble choices.
