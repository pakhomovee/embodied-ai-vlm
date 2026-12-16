# Initial cube rotation and fixed fingertip contact

The experimental `patch` model reduced the abrupt roll in Sort 28. **Keep the baseline for evaluation.** The patch preserved every nominal verdict, but did not improve overall image similarity or perturbation robustness. These are recorded-motion replays. No policy inference, edits to actions or changes to scoring were involved.

## Contact model

In the [finger study](ta-fingers.md), changing both rigid shapes and adding a passive joint lost eight net nominal successes. This test instead retains the original geometry, six drives, friction coefficients, placement, solver frequency and clearances. Only the distal section of the fixed left finger receives a PhysX torsional friction patch with 3 mm radius and 1 mm minimum radius. The values are experimental and have no direct hardware measurement. This resists twist about the contact normal. The moving jaw, mount, right arm and all default runs remain unchanged.

We screened fixed and moving contact changes separately on eight diagnostic starts, including friction, predictive distance, rest offset and torsional resistance. The fixed patch kept all eight and reduced the extreme Sort 28 rotation. The screen included previously inspected recordings, so results on the reserved split are descriptive.

## Sort 28 at 240 Hz

The real wrist footage shows little change in the visible green silhouette at frames 322–325. Its area stays between 46,839 and 47,980 pixels. The white face marking in simulation is not reliable ground truth because the archive does not give the printed-face identity. Silhouette and timing comparisons cannot recover exact 3D orientation.

The fixed finger first grazes green at frame 284 in both runs. By frame 320 the horizontal center travel differs by about 0.26 mm. On the baseline a moving-finger impact at 322 spins the cube at 69.77 rad/s. One frame later the original top face is tilted by 50.8°. By 325 it has turned through 90°. The patch changes the earlier interaction, allowing the moving jaw to begin loading at 321.375. Both runs grip at 335. The new trajectory still pushes the cube 19.63 mm before gripping, compared with 10.21 mm on the baseline.

[Impact measurements](../../experiments/records/ta-rotation-impacts.csv) cover 13 starts, both models and 129 ticks per window from frames 319 through 335. Impulse is the sum of magnitudes at loaded moving-jaw contacts per tick. The preceding gap is the minimum signed separating-axis gap across the three cooked convex shapes against the cube. It differs from a solver contact point's signed separation, so a discrepancy warrants further inspection and does not by itself prove a solver defect.

| Nominal Sort 28, frames 319–335 | Baseline | Patch |
|---|---:|---:|
| Peak moving jaw impulse, mN·s | 100.74 | 28.08 |
| Peak angular speed, rad/s | 69.77 | 5.63 |
| Separation reported at peak impulse, mm | −3.81 | −3.30 |
| Independent preceding gap, mm | −0.46 | −0.13 |
| Peak tilt at 240 Hz | 91.07° | 0.37° |

Over the full two-second approach sampled at 30 Hz, peak tilt changed from 90.03° to 23.29°. That longer window includes an earlier tip. At +1 mm X both models still reach 92.2° during closure. Across the 13 starts, two rolls above 45° became one. Median peak impulse fell from 51.01 to 31.79 mN·s.

## All TA demonstrations

[Nominal results](../../experiments/records/ta-rotation-outcomes.csv) use the [refitted placement](ta-placement.md). Every individual outcome matched, with Lift 50/50, Stack 85/100 and Sort 80/100. Of the 221 visually likely successes, 195 passed. Of 26 ambiguous clips, 20 passed. Stack 63, the labeled failure, and both incomplete clips failed. This very small negative set does not establish a general false-positive rate.

We paired 5,550 synchronized views and 350 contact traces. Both endpoints were within three frames for 87/99 measurable green Sort intervals, 87/99 red and 85/98 Stack, unchanged and below 95%. Lift release times are censored. The left wrist pickup median error rose from 42.77 to 43.72 px and P90 stayed 97.03 px. Neither left session met the 10% median improvement target. Mean 80×60 left wrist error rose from 36.343 to 36.428.

The [extra rotation audit](../../experiments/records/ta-rotation.csv) tracks the last 60 frame intervals through the start of recorded jaw closure. Sort 29 has no such event. Every fifth frame plus all final 16 frames gives 2,475 paired wrist observations across 99 recordings. The largest visible green silhouette uses the existing color and area thresholds. We average intersection over union on the 2,066 real-visible samples within each episode, then weight episodes equally. An absent simulated cube scores zero when the recorded one is visible. Visibility disagreement is 134/2,475 in both versions.

- Average silhouette overlap changed from 0.5572 to 0.5567. A paired episode bootstrap gives a 95% change interval of −0.00143 to +0.00001.
- Sort 28 overlap in frames 322–325 improved from 0.536 to 0.589, but over the approach it dropped from 0.552 to 0.531. At 335 the patch shows 110,883 green pixels versus 53,553 recorded.
- Sort 8 still tips. Its moving jaw contacts first at frame 201, before the audited closure window, and neither simulation grasps green. The real video shows the cube turning and the demonstrator recovering. Suppressing all rotations would erase a real part of this motion.

## Perturbations

[Full grid counts](../../experiments/records/ta-rotation-robustness.csv) use the [same paired protocol](ta-robustness.md). All 2,600 trials were rerun. The 11 overlapping starts in episode 70 also passed after minimal separation.

| Test | Original placement, baseline → patch | Refit, baseline → patch |
|---|---:|---:|
| Nominal /100 | 78 → 78 | 80 → 80 |
| ±0.5 mm /400 | 309 → 308 | 308 → 307 |
| ±1 mm /400 | 306 → 307 | 311 → 311 |
| ±2 mm /400 | 306 → 306 | 309 → 309 |
| All shifted /1,200 | 921 → 921 | 928 → 927 |
| Pass every start /100 | 67 → 68 | 71 → 71 |

Only three verdicts changed. Original 10 gained +1 mm X and original 64 lost −0.5 mm Y. Refit 28 lost +0.5 mm Y. The refit reserved shifts went from 166 to 165 of 240. The nine sensitive nominal successes still moved a median 9.85 mm before grip. The gates remain 80 fully robust episodes, ≤5 mm pre-grip travel and no nominal losses. Only the last gate passed.

Next, inspect moving-tip contact normals, distances and impulses against the cooked mesh at the same solver phase, especially for the +1 mm case. Compare a local moving-tip shape approximation with matched physical dimensions. Verify the initial graze and direction of displacement from the wrist before treating reduced spin as a successful fix.

## Reproduce

Use the archived LeRobot data and SAPIEN. Use fresh output directories for new builds. The audit and grid commands resume complete episode files. The baseline reference and grid are generated by the [finger study commands](ta-fingers.md#reproduction).

```sh
uv run --locked --extra lerobot-data python -m scripts.audit_ta_fingers --model patch --out runs/rotation
uv run --locked --extra lerobot-data python -m scripts.ta_robustness --finger-model patch --out runs/grid
uv run --locked --extra lerobot-data python -m scripts.ta_robustness --finger-model patch --out runs/grid --separate --episodes 70
uv run --locked --extra lerobot-data python -m scripts.report_ta_fingers runs/rotation/patch runs/reference runs/grid runs/grid/patch
uv run --locked --extra lerobot-data python -m scripts.report_ta_robustness runs/grid/patch
uv run --locked --extra lerobot-data python -m scripts.audit_ta_rotation
uv run --locked --extra lerobot-data python -m scripts.report_ta_rotation runs/ta-rotation
uv run --locked --extra lerobot-data python -m scripts.audit_ta_impact
uv run --locked --extra lerobot-data python -m scripts.view_ta --setup ta_contact --task sort --episode 28 --refit-green --finger-model patch
```
