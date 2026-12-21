# Phase 4a.3 · Workspace camera calibration

**Decision — retain Phase 3b as the benchmark.** The unified profile is available for diagnostics. None of the four wrist groups met both center-error gates. All paired median change intervals include zero. Keep physics tuning on hold.

[Interactive comparisons](../../runs/unified/index.html) · [Results and gates](../../experiments/records/unified.json) · [Right checker poses](../../runs/mount-fit/right.html)

## What transferred

All 115 matched corners in 13 right-wrist captures were the nearest same-polarity grid locations under the unified optics with the TA arm prior. This is a consistency check on prior-assisted identities. Both planar pose hypotheses and residuals are in the results. The unified mount alone still gives 47–69 px median errors across these captures. The previous folded-arm correction achieved 10.73 px when excluding whole posture groups. Zero of 67,343 right-arm demonstration frames met its five-angle validity check. No demo received that correction. The TA left camera never observed the grid.

The scaled TA sensitivity matrix spans singular values from about 501 to 0.000014. Many different base, mount, joint and encoder changes can explain essentially the same pixels. We retained the original encoder conversions, link dimensions, joint zeros and roots. We tested bounded yaw and load proxies as local linear diagnostics. On validation, adding yaw to the joint-zero fit gave 7.03 versus 7.03 px Sort right outline error and 16.33 versus 16.32 px left. This provides no basis for a global posture correction.

We reused the five photo measurements, 25° CAD carrier and TA lens model. The right-only transfer produced 33.17 px median left finger residual on fit landmarks. The shared assembly with side tolerances and up to 2% focal difference gave 2.80 px there. Those landmarks participated in fitting. Test annotations gave 5.64 px fixed and 17.27 px moving on the left. The moving finger residuals on the right were 15.14, 27.42 and 13.62 px for Lift, Stack and Sort. Investigate measured jaw opening and fingertip correspondence before allowing more camera motion.

## How well does the policy see cubes?

Each cell gives median / P90 cube-center error in native pixels. The intervals use 2,000 episode bootstrap draws, seed 42. The first 50 reserved episodes across all tasks contribute 560 camera images, including top views. Earlier phases have inspected these episodes. A color centroid is affected by occlusion, motion, markings and lighting as well as geometry.

| View | Paired detections | Phase 3b | Physical mount | Unified | 95% change from Phase 3b |
|---|---:|---:|---:|---:|---:|
| Lift right | 40/40 | 13.00 / 25.12 | 13.65 / 25.80 | 13.58 / 25.63 | −1.21 to +2.70 |
| Stack right | 80/80 | 8.73 / 20.67 | 8.76 / 24.18 | 8.98 / 24.51 | −1.13 to +2.13 |
| Sort right | 63/80 | 11.99 / 21.27 | 12.48 / 25.75 | 12.40 / 24.94 | −2.04 to +2.78 |
| Sort left | 78/80 | 31.42 / 89.01 | 29.32 / 85.08 | 30.09 / 86.21 | −5.96 to +3.15 |

Sort right changed from 11.63 to 12.99 px early and 12.64 to 10.50 px late. Sort left changed from 39.92 to 38.98 px early and 25.73 to 22.91 px late. The same geometry across both periods does not close the gap. The overhead camera kept its two original placements.

## Independent observations

The archive pass used all timestamps. It required five distinct overhead observations within ten frames, under 1.5 mm planar spread and 3° yaw variation modulo cube symmetry. It screened proximity using the modeled tips, required a fresh wrist silhouette and excluded the final four frames before the indexed closure. These are selection proxies. Only complete wrist hulls entered the independent planar XY fit. Table support and a 30 mm cube were assumed.

| Group | Qualifying frames / episodes | Reserved complete wrist hulls | XY disagreement median / P90 mm |
|---|---:|---:|---:|
| Lift right | 1,003 / 44 | 12 | 1.78 / 5.50 |
| Stack right | 2,205 / 94 | 134 | 5.63 / 10.11 |
| Sort right | 48 / 16 | 0 | Unverified |
| Sort left | 146 / 28 | 30 | 4.39 / 10.72 |

When withholding the wrist entirely, median silhouette error changed from 16.87 to 15.20 px on Sort right and 43.99 to 45.76 px on Sort left. Direct evidence coverage remained 2,751/5,035 and 105/2,775. This blocks using the inferred paths for contact fitting. Timing sweeps at ±0.5 and ±1 frame use the same selected observations. Only eight reserved Sort-right anchors were available even with partial hulls. Retain the original timing.

Development top images produced four 1 mm raster maps of persistent dark strip edges without imposing straight lines or square cells. Median candidate widths were 16–17 mm. Tape matches are diagnostics from selected offsets, screened by proximity under any candidate. Their errors are conditional. The viewer overlays projected strip samples, candidate lines, board or fingertip outlines and centroid differences. The field-of-view diagram projects corner rays to the table. The image comparisons keep cubes at initial positions and set measured joints directly.

## Physical checks and limitations

All 250 free replays preserved the first terminal outcome and tick, with identical sampled joint angles and cube centers at 240 Hz. Lift, Stack and Sort reproduced 50, 83 and 77 simulator successes. No physics parameters changed. The 1,090 perturbations were conditional on a kinematic change and were not repeated.

For six Sort validation episodes, sample every 24 ticks and retain the strongest loaded gripper–shoulder point per side. All nine retained points lay within 0.26 mm of the gripper triangle surface and 0.92 mm of the shoulder surface after rounding. This does not establish physical clearance. No collision was disabled.

The synthetic perturbation check recovers a known joint zero, camera pose, focal length, distortion and timing from noisy known targets with missing and repeated frames. Median clean reprojection residual was 0.051 px. Real observations lack those perfect correspondences. Local bootstrap intervals apply to linearized diagnostic coefficients only. The profile uses existing CAD axes, photo ratios and camera response. New multiview phone-camera bundle adjustment, link-axis estimation, full-video screw and housing tracking, explicit blur recovery, and a real-world clearance or absolute-position check remain unresolved. Tape evidence and independently annotated fingers serve as checks rather than optimization targets. No claim of physical calibration across the full workspace is supported.

## Reproduce

Use the existing demonstration, Phase 4a, physical mount and paired-arm caches. Start with fresh unified outputs after changing any input because render and reconstruction jobs resume by filename. The simulator commands require SAPIEN.

```sh
for stage in archive tape screen fit validate contact render
do
  .venv/bin/python -m scripts.unified.$stage || break
done
.venv/bin/python -m scripts.paired_arm.reconstruct --unified-calibration
.venv/bin/python -m scripts.unified.report
.venv/bin/python -m scripts.view_ta --setup station_8490 --task sort --episode 18 --unified-calibration
```

The scorecard stores median, P90 and maximum by profile. Validation arrays prefix these with the number of observations. The linear screen reports zero-based columns in order of root XYZ mm, five joint zeros in degrees, five fractional span changes, folded yaw and load amplitude in degrees, camera translation mm and rotation degrees. Synthetic parameter order is shoulder zero, translation XYZ, rotation XYZ, focal length, k1 and timing in frames.
