# Partial-occlusion tracking

[Interactive before and after](../../runs/occlusion/index.html) · [Trajectory export](../../runs/occlusion/cube_trajectories.parquet) · [Paired scores](../../experiments/records/occlusion.json) · [Wrist edge check](../../experiments/records/occlusion-edge.json)

The experimental tracker estimates one 30 mm rigid cube per color in the archive. It uses both Sort wrist cameras, the session-matched overhead camera and measured joints. No simulated trajectory, episode outcome or assumed grasp enters the fit. The original Phase 4b tracker and all simulator defaults are preserved. The recommended export retains the old Stack green pose because the new tracker made its withheld predictions worse. Treat the other recommended estimates as diagnostic evidence only. No group has established 80% reliable interaction coverage.

## How to inspect

Open the viewer at Sort 8 frame 252. Orange is the old projected cube outline and cyan is the new one. Toggle visible color to see which parts of the cube could actually be seen. Scrub or play the sampled frames around closure. The charts contain all recorded times and omit unsupported positions. The image overlays can show unconstrained hypotheses, labeled C or D. Switch between the two wrist views to check the other hand.

![Sort 8 at 252, 23 at 244 and 53 at 205](../../runs/occlusion/examples.jpg)

The three examples show recovered left-hand estimates. These were selected for inspection and are not an unbiased test. A cube outline can legitimately extend behind a finger or cross the image boundary.

## What changed

- Recover dark green faces from wrist frames using color dominance and relative chroma. Keep the existing top detector and camera models. Reject repeated frames as independent evidence.
- Fit the projected support of the same 3D cube to synchronized observations. The active wrist is selected using area and distance to the tool. A partial top patch supplies a strong lower bound on extent and a much weaker upper bound. An image edge is a clipping boundary. Use up to six long, non-border wrist edges as additional constraints.
- Compare table, free and gripper-relative pose seeds. Refine positions and orientations with robust errors, motion regularization, camera-specific time offsets and a table constraint. Closed jaws are a weak prior. The missing-wrist fallback uses approximate local centers from development episodes. A fallback alone cannot upgrade evidence.
- Interpolate up to five completely unobserved frames bracketed by visible frames. Use local coordinates only when both endpoint patches support nearly consistent offsets at the same closed hand. Longer complete gaps stay unknown. A and B are heuristic evidence classes. A requires two fresh compatible views, B moderate support. C indicates short interpolation and D insufficient evidence. The geometry is recovered only up to the cube's rotational symmetries. The tracker does not decode printed face identity. Orientation and acceleration during occlusion remain especially uncertain.

## Validation

Compare identical observations in archived episodes with index modulo five equal to three. These are development benchmarks because earlier iterations examined this archive. Partial views use the original tracker’s near-tool mask within 85 mm plus a weak or missing top footprint, insufficient top support or a clipped wrist contour. The sample definition is shared by both methods. This is a proxy for occlusion, not a human label.

For the short-gap test, remove three consecutive timestamps from all cameras in every 13-frame cycle, shifting the pattern by episode. Refit both versions without the removed images. Evaluate only fresh usable original contours on common frames. The offline tracker can use future frames. Median silhouette support errors below are in native pixels. These are different from the earlier policy-render color centroid errors.

| Reserved partial views | Top before → after | Wrist before → after | A/B count before → after over fixed visible interaction set |
|---|---:|---:|---:|
| Sort left green | 9.31 → 5.22 | 33.80 → 27.16 | 585 → 1,030 / 2,703 |
| Sort right red | 1.69 → 2.54 | 12.94 → 6.79 | 2,778 → 3,245 / 4,990 |
| Lift red | 5.59 → 3.30 | 10.77 → 7.15 | 501 → 621 / 1,201 |
| Stack red | 4.75 → 3.37 | 10.76 → 7.25 | 1,398 → 2,130 / 3,552 |
| Stack green | 6.57 → 8.50 | 64.51 → 76.19 | 752 → 757 / 2,563 |

Sort left uses 391 withheld top observations and 446 withheld wrist observations across 20 reserved episodes. The respective P90 errors went from 31.60 to 11.97 px and 99.08 to 96.94 px. The median improved in 18 and 16 episodes respectively. Only 565 of the 1,030 new A/B samples have grade A. Grade assignment changed, so the coverage gain alone cannot substantiate accuracy.

The complete-camera removal test is harder. When the overhead camera is removed, left partial top predictions improve from 12.49 to 8.77 px. Removing the left wrist instead changes the partial wrist median from 42.45 to 42.68 px and P90 from 117.45 to 128.89 px. One camera cannot consistently recover the missing depth.

The original green detector misses shadowed faces. On all fitted partial left-wrist samples the residual against its contour worsens from 22.78 to 25.03 px. Against the revised contours it improves from 16.36 to 7.28 px. A separate direct image check searches for sustained green transitions without consulting either prediction, then compares projected upper edges on common columns. Across 357 sampled frames in 20 reserved episodes the median fell from 21.25 to 9.16 px and P90 from 103.92 to 39.08 px. Seventeen episode medians improved. This checks alignment on images also used by the fit. It is not independent physical ground truth. Missing edge intersections were counted separately. No absolute millimeter accuracy, force, slip or contact timing is certified.

## Reproduction and data

Use the original demonstration videos, Phase 4b track checkpoints, feature caches, camera calibration and event tables. Generate in the following order. Clear or version the derived caches separately if the input archive or detector changes. Checkpoints resume by filename.

```sh
for stage in masks frames run report examples edge_check
do
  .venv/bin/python -m scripts.occlusion.$stage || break
done
.venv/bin/python -m unittest tests.test_occlusion tests.test_phase4b tests.test_phase4
(cd runs/occlusion && node ../../scripts/occlusion/check_viewer.js)
```

The compressed export contains all 125,752 cube timestamps across 450 trajectories. Task identifiers 0/1/2 denote Lift/Stack/Sort. Green is 1. Pose columns store XYZ meters then WXYZ quaternions. Use recommended_pose with recommended_grade for downstream work. The previous and experimental pose columns remain available for comparison. Grades 0/1/2/3 mean A/B/C/D. Exclude C/D rows from physical scoring even if a numeric hypothesis is present. Velocity and uncertainty columns refer to the experimental fit only. The first three velocity components use m/s and the last three rad/s. Uncertainty values are heuristic scale estimates, not calibrated confidence intervals.

The top and wrist arrays store paired old/new errors in columns 0–1 for the standard fit, 2–3 for camera omission, 4–5 for temporal omission, 6 for the partial-view indicator, 7–8 for the revised contour fit and 9–10 for temporal omission with revised contours. The blocked flag specifies the pattern, with withholding scores computed on validation and reserved episodes only. Omitted observations do not enter the fit. Each numeric score compares the two methods on the same target contours. The scorecard summarizes count, median, P90 and maximum with episode-level resampling using seed 42.
