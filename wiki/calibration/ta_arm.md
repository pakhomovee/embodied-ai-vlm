# TA arm calibration hypotheses

We tested three ways to interpret the TA follower's joint readings for a policy trained in simulation. The same offset is added to feedback and subtracted from absolute targets. **These are offline hypotheses about joint zeros.** None is a measured hardware correction or a change to the saved motor limits.

[Closed-loop comparison](ta_closed_loop.md) · [Calibration reliability](../../console/reliability.md) · [Bootstrap and sensitivity tables](../../console/estimates.md)

## Three hypotheses

| Hypothesis | Meaning | Evidence |
|---|---|---|
| A · No offset | Use follower degrees directly as the policy's joint angles. | Baseline for testing whether any extra correction helps. |
| B · Fixed camera center | Use the original replay fit with the wrist lens center held at (2, 66.3, −8) mm in gripper coordinates. | [Original fit](../../configs/setup/ta_fixed.yaml) using jaw landmarks, wrist cube silhouettes and closure geometry. Camera aim and focal length were fitted. |
| C · Movable camera center | Allow the lens center to move during the fit and use the resulting joint offsets. | The `free` rows in the [refit results](../../console/fits.jsonl) use the same calibration episodes and observations as B. The fitted mount stays rigid during a rollout. |

All values below are additive offsets in degrees, rounded for display. In Sort, assemble left then right. Lift and Stack take the right row only. Gripper opening remains in percentage points with zero offset.

| Arm | Hypothesis | Shoulder pan | Shoulder lift | Elbow flex | Wrist flex | Wrist roll |
|---|---|---:|---:|---:|---:|---:|
| Right | A | 0 | 0 | 0 | 0 | 0 |
| Right | B | −1.51 | +1.93 | −10.91 | −2.37 | +0.58 |
| Right | C | −2.13 | +0.25 | −7.89 | −5.00 | +3.89 |
| Left | A | 0 | 0 | 0 | 0 | 0 |
| Left | B | −2.93 | −0.80 | −5.56 | +0.23 | −0.12 |
| Left | C | −3.06 | −0.73 | −5.34 | −2.21 | +4.47 |

The right elbow is the largest difference from A. Both B and C reproduce the reserved right pinch positions to roughly 7 mm median error. The elbow, shoulder lift and wrist flex can compensate for one another. Evaluate the complete vectors together. The measured encoder spans determine scale and do not resolve this ambiguity.

## Where the conversion belongs

For one arm, let `d` be the five offsets followed by zero for the gripper. The simulated follower reports positions relative to its calibrated midpoints. The simulator separately converts between follower and physical model coordinates inside [JointDrive](../../src/so101/actuator/joints.py).

```python
policy_state = measured_follower_state + d
follower_target = decoded_policy_target - d
previous_policy_target = applied_follower_target + d
```

The previous target is the reference for the next command's slew limit. Apply the inverse to every row in the action chunk. The environment and policy run in degrees and jaw percent. A v2 normalized console would require converting the first five channels into degrees before the addition and converting back after subtraction. For each joint, degrees per normalized unit equal `(range_max − range_min) × 360 / (200 × 4095)`. The [archive audit](../../console/README.md) explains the separate reset convention.

The adapter leaves the reset, base location, camera projections and jaw decoder unchanged. The simulator geometry is an independent choice. A B adapter can run against a C geometry, for example. A good result when both use the same fit is insufficient evidence of transfer to the lab.

## Geometry variants in the experiment

| Simulator | Arm and cameras |
|---|---|
| [ta](../../configs/setup/ta.yaml) | Earlier TA jaw and wrist calibration with no extra joint or base shifts and the earlier overhead view. |
| [ta_fixed](../../configs/setup/ta_fixed.yaml) | B geometry, including the fitted base translations, wrist optics and tape-aligned overhead views. |
| movable | Replaces the joint, base, wrist translation, aim and focal parameters of ta_fixed with the joint fit underlying C. Keeps the same front view. No fitted video time shift is applied. |
| [ta_refined](../../configs/setup/ta_refined.yaml) | The [Stack](../../configs/ta_session/ta_refined_stack.yaml) and [Sort](../../configs/ta_session/ta_refined_sort.yaml) session fits include appearance and physical changes. Lift keeps the ta_fixed physics and uses the updated [camera calibration](../simulation/camera-validation.md). |

Because the geometry variants also differ in optics or dynamics, compare A, B and C **within** a geometry to isolate adapter effects. The [evaluation driver](../../console/evaluate.py) reads full-precision values for both arms. No home arm offsets or home wrist adapter are used.
