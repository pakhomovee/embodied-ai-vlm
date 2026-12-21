# Left-arm tracking and paired camera audit

**Decision — retain Phase 3b.** A wider simulated range removes the arm-joint range violations, but the left gripper still presses against its shoulder while folded. A constant encoder-zero change can hide the problem in joint space and break the camera geometry. None of the candidates passed the combined checks. This is a development benchmark. Prior calibration phases inspected the reserved episodes.

[Open the offline comparison](../../runs/paired-arm/index.html) · [Machine-readable results and gates](../../experiments/records/paired-arm.json) · [Per-episode channel diagnostics](../../runs/paired-arm/channels.json)

## What is actually different

Both assemblies have the same nominal chain and the five main drives use 80/8/10 stiffness, damping and force limit. Their encoder spans, fitted zeros, world transforms, jaw calibration and nominal jaw damping (0.46 left, 0.42 right) differ. A right-hand reference is useful in local gripper coordinates. Copying side-specific offsets between assemblies changes their world poses.

Across 100 Sort replays, the gripper–shoulder pair carried load on 107,785 of 131,229 stationary left ticks (82.1%) and 31,391 of 144,219 right ticks (21.8%). Stationary means the largest recorded arm speed was below 1°/s, excluding the jaw. For this contact census the 30 Hz centered velocity classification was held for eight ticks. We sum magnitudes of contact impulses for the pair and threshold at 0.0001 N·s per tick. The median loaded stationary impulse was 0.226 N·s left and 0.032 N·s right. These are simulator measurements only.

| Phase 3b stationary gripper-origin error | Median | P90 |
|---|---:|---:|
| Left with that contact | 7.26 mm | 10.81 mm |
| Left without that contact | 1.19 mm | 3.84 mm |
| Right with that contact | 0.99 mm | 3.78 mm |
| Right without that contact | 1.52 mm | 1.82 mm |

These conditional errors sample every eighth tick. Different folded postures confound the comparison. Contact provides a mechanical explanation for the simulated deflection. The videos cannot establish whether the same two housings touched physically. In Sort 51 at tick 400, widening the stops reduced shoulder error from +4.2° to −0.3°. A 0.28 N·s impulse remained and the elbow and wrist errors were −2.4° and −3.4°. Removing that collision without validating clearance could permit interpenetration.

## Four controls

1. **K1, measured angles.** Direct pose rendering isolates camera and geometry. No drive tracking enters these images. A static initial cube may already have moved, especially in Sort 8. Its largest left image mismatch is visible in the [recording, Phase 3b and candidate triptych](../../runs/paired-arm/renders/sort-8-left-left_wrist-256.jpg). Omitting Sort 8 for diagnosis still leaves a 29.46 px median and 75.89 px P90. All gates include it.
2. **K2, cubes removed.** Validation episodes 1, 6, 51 and 56 cover both overhead placements. Each recorded local trajectory drove both arms in turn. Base-relative tip differences across identical trajectories were below 0.001 mm median and 0.025 mm P90 without gravity and table, 0.015 mm P90 with gravity, and 0.016 mm P90 with table and nominal jaw damping. Peak workspace difference reached 3.43 mm. Self-contact stayed enabled. The first two controls equalized jaw damping only for isolation. Each side's own trajectory was also tested. With the table and no cubes, median errors were 3.40 mm left and 1.63 mm right. That gap precedes cube physics.
3. **K3, finite drives and free cubes.** Full 240 Hz replay of all 250 demonstrations with 30 Hz source inputs. Initial cube and recorded path hashes matched the original Phase 3b runs. The first terminal result is retained. No changes to friction, masses, contact shapes, solver, drive gains, task scoring, hardware or recorded commands. The separate experiments below change only simulated travel, fitted zeros or path projection.
4. **K4, action proxy.** The existing action replay produced 7.20 mm left and 4.40 mm right median on the same four clips. We compared identity, affine, delta and previous-state response models over −3 to +5 frames. Only free windows with 11 consecutive geometrically supported samples were used. Sort had just 58 left and 39 right reserved center frames. Several left affine fits favor a four-frame lead. Smooth trajectories and small samples do not establish leader units or a hardware delay. Keep this channel excluded from physical inference. See the [fits](../../runs/paired-arm/actions.json).

## Mechanical candidates

The grid uses development extrema only, with each outward extension in 0.5° steps through 10°. B0 denotes Phase 3b. B1 shifts zeros to cover the recorded range. B2 retains zeros and shares a lower shoulder limit of −104.5° and upper wrist-flex limit of 103°. B3 applies 15% of the B1 zero shift before the range search. B4 projects reset and measured targets into the original limits and scores against the original path. B1, B3 and B4 were screened on eight Sort validation clips (1, 6, 11, 16, 51, 56, 61, 66). Only B2 advanced to the full runs.

| Validation control | Left stationary median on eight clips | Left wrist outline median on validation tracks | Overhead board median |
|---|---:|---:|---:|
| B0 | 7.09 mm | 16.51 px | 5.96 px |
| B1 | 1.14 mm | 67.62 px | 20.73 px |
| B2 | 6.90 mm | 16.51 px | 5.96 px |
| B3 | 5.08 mm | 20.96 px | 3.44 px |
| B4 | 7.09 mm | — | — |

B1's tracking reference moves with its zero correction. The independent visual residual rejects that apparent improvement. The baseline shoulder exceeded its lower stop during 37.23% of left and 8.04% of right Sort ticks. B2 removed arm range violations. The left jaw still exceeded its calibrated interval on 32.67% of ticks, by at most 0.565 percentage points. The five non-jaw channels round-trip within 0.000012 normalized units. Cap counts in the channel log are PD demand estimates. They do not measure actual motor torque.

## Reserved tracking

Entries are median / P90 gripper-link origin error in mm. Stationarity here uses the 240 Hz interpolated recording. The phase windows are relative to jaw closure, from −30 through before −8 frames, ±8 frames and after +8 through +30. These windows are proxies for physical events.

| Group | Phase 3b | B2 |
|---|---:|---:|
| Lift stationary | 2.67 / 4.47 | 2.64 / 4.44 |
| Stack stationary | 0.97 / 3.73 | 0.77 / 2.13 |
| Sort right stationary | 1.52 / 1.89 | 1.51 / 1.84 |
| Sort left stationary | 7.15 / 12.47 | 7.10 / 12.39 |
| Sort left approach | 3.03 / 5.23 | 3.03 / 5.24 |
| Sort left closure | 3.19 / 5.44 | 3.25 / 5.45 |
| Sort left lift | 4.37 / 6.70 | 4.41 / 6.74 |

The left stationary tip median worsened from 11.38 to 14.91 mm. Median angle error grew from 3.01° to 4.91°. For the stationary origin the paired median episode change was 0.00 mm with a 95% bootstrap interval of −0.30 to +0.02 mm (2,000 resamples, seed 42). The distinction between pooled ticks and episode medians matters for long parked intervals.

## Optical controls and reconstruction

All optical trials use the Phase 3a camera times, original Sort split before episode 49, radial coefficient −0.495 and the existing per-side arm and base calibration. C1 uses the mean right mount in physical gripper coordinates and 1,200.5 px focal length. C2 allows a separate shared mount per side. C3 also allows ±2% focal length and ±5 px center shifts. Mount bounds are componentwise ±3 mm and ±2°. Fit on development pre-closure tracks with exclusions listed in the camera script. Earlier calibration and fingertip landmarks are reused. The paired optical trial uses C2 right and C3 left. Its left focal length hits the lower bound (1,176.49 px). Real lens equivalence remains unverified.

| Left model | Reserved outline median / P90 | Fingertip landmark median |
|---|---:|---:|
| Phase 3b | 20.51 / 58.85 px | 2.49 px |
| C1 | 26.55 / 67.96 px | 36.18 px |
| C2 | 22.40 / 61.91 px | 9.81 px |
| C3 | 21.59 / 61.18 px | 4.06 px |

The board median remained 6.90 px. Across 560 camera comparisons, 78 of 80 left wrist pairs had cube-center detections in both renders and recording. Median / P90 changed from 31.40 / 88.59 to 31.37 / 87.04 px. Early median changed from 39.90 to 39.36, late from 25.72 to 25.14. Early P90 worsened slightly. Sort right median changed from 11.99 to 12.35 px. Top optics were frozen. Small differences in repeated render and detection outputs are not evidence of top recalibration.

On a separate subset with three recent clean overhead observations within 2 mm of one another, substituting their median XY in projection alone moved reserved left outline median from 30.20 to 27.39 px and right from 6.47 to 9.35 px. This diagnostic never changes replay initialization. The evidence does not justify a global cube position correction.

Both reconstruction passes retain all 450 tracks and suppress repeated observations. They censor silhouette directions near projected jaw hulls, downweight changes in gripper-relative motion only under sustained visual support and remove withheld pixels before initialization. The jaw mask is a geometric approximation. We did not independently verify printed-face orientation or resolve occluded interactions. The visible denominator is frozen from Phase 4a. The paired model gives the following reserved results.

| Group | A/B frames before → paired / visible | Withheld top median / P90 px | Withheld wrist median / P90 px |
|---|---:|---:|---:|
| Lift red | 466 → 465 / 1,331 | 8.63 / 35.15 | 9.98 / 29.02 |
| Stack red | 1,311 → 1,303 / 3,769 | 7.22 / 30.15 | 13.42 / 35.06 |
| Stack green | 603 → 598 / 2,685 | 9.36 / 40.13 | 68.85 / 124.53 |
| Sort left green | 120 → 105 / 2,775 | 12.99 / 40.39 | 45.57 / 111.35 |
| Sort right red | 2,758 → 2,774 / 5,035 | 4.20 / 16.86 | 16.54 / 31.14 |

Matched synthetic sliding, lifting and occlusion passed the 1 / 3 mm median / P90 checks. The worst synthetic median was 0.85 mm. Real coverage, top validation and left wrist prediction fail. Independent event timing, metric ground truth and real contact forces remain unverified. No reconstruction is promoted to ground truth.

## Regression and next decision

| Task | Phase 3b → B2 successes | Lost | Gained | Sensitivity flips by episode, before → after |
|---|---:|---|---|---:|
| Lift | 50 → 50 | none | none | 0 → 0 |
| Stack | 83 → 80 | 15, 42, 67 | none | 4 → 4 |
| Sort | 77 → 80 | none | 54, 72, 78 | 6 → 6 |

The 1,090 reserved variants include identical repeats and one-factor cube XY, yaw and jaw-timing perturbations. No new nominal cube flag bits appeared by episode and role. That check does not exclude additional occurrences of an existing flag. Sort 54 includes human intervention. Counts measure simulator outcomes only. Stack fails its 82 minimum. Episode splits follow modulo five, with 1 for validation and 3 for reserved evaluation.

**Next experiment.** Check the folded-pose clearance independently using the visual meshes, collision hulls and real overhead silhouettes at the same recorded poses. Separate a calibration error from a collision proxy that occupies empty space. Compare left and right in identical local coordinates. Preserve self-collision, the existing solver and all cube contacts until clearance can be justified. Then recheck held-out wrist predictions with independently supported moving-cube poses. Defer actuator and grasp tuning.

## Reproduction

Run from the repository root with the existing Phase 3b and Phase 4a caches. Use a fresh output directory by archiving runs/paired-arm before changing the experiment. Checkpoints otherwise resume by filename. The offline render and dynamics commands require SAPIEN. The HTML can be opened locally alongside its renders directory.

```sh
for stage in common bench matched census camera render placement actions audit reconstruct
do
  .venv/bin/python -m scripts.paired_arm.$stage || break
done
.venv/bin/python -m scripts.paired_arm.reconstruct --paired
.venv/bin/python -m scripts.paired_arm.report
.venv/bin/python -m scripts.view_ta --setup station_8490 --task sort --episode 51 --paired-arm
```

The viewer’s first sustained error means three frames above 5 mm. Tracking graphs sample at 30 Hz, contact bars aggregate eight ticks, and image selection is independent. The scorecard tracking arrays use median, P90 and maximum rows with origin mm, tip mm and angle degrees columns. Contact arrays count total, stationary, stationary loaded, all loaded, table loaded and deep-separation ticks or episodes. The motion response arrays contain best integer velocity lag in frames, velocity and acceleration residuals in rad/s and rad/s², and peak reversal residual in degrees.

## December 17 TA recovery

[All 18 top, left and right triplets](../../runs/paired-arm/ta-triplets.jpg) · [Per-image evidence](../../experiments/records/paired-ta.json) · [TA wrist at 16:44:18](../../runs/paired-arm/left.png) · [Sort 51 first wrist frame](../../runs/geometry/samples/sort-51-left_wrist-0.png)

The complete session ZIP contains 18 left wrist PNGs, each with a front and right view in the same capture folder. The other calibration ZIP repeats the 16:44:18 left image byte-for-byte after decoding. Captures are grouped by host capture, with no exposure synchronization guarantee. The later JSONL logs contain command and timing records without additional image streams.

All 18 triplets were visually inspected, including the empty-table control and the four 16:36:18–34 attempts that failed the board test. For each, the audit first aligns the top view to tape and locates the sheet independently using the 21.12 mm grid. The 13 accepted top views match the right wrist and none match the left. The four sheet placements are described in [the session audit](ta-session-audit.md). On those 13 poses, left-joint ranges were 0.176°, 0.088°, 0.176°, 0° and 0° with a jaw range of only 0.133 percentage points. Treat this as one effective left pose.

An unrestricted 3 × 3 OpenCV search returns candidates in 17 left images. Their centers lie inside the textured upper-left surface with estimated spacing 11–34 pixels. The seven right detections from the same blind search have spacing 130–132 pixels. The independent alternating-quadrant check finds nine isolated left hits, all near the same moving finger at (284–285, 387), and 157 right hits. There is no recoverable left checker grid. A successful detector return on the left would silently calibrate against texture.

The left images are useful as a separate mechanical and imaging check. Fit the sloping upper fixed-jaw edge over columns 110–180 and evaluate its row at column 145. TA median row 404.45 (18/18 usable), demo median row 380.50 (98/100 usable initial frames). This 23.95 px difference is a local appearance discrepancy. Blur, illumination, crop, camera seating and edge selection can all affect it. It is not a measured principal-point offset. Do not shift the demo camera by 24 pixels. Reproduce with `.venv/bin/python -m scripts.paired_arm.ta_evidence`.

Use the right grid as a prior for shared optics. Anchor the demo left optical pose with fixed and moving finger contours across jaw openings and use the overhead camera to predict visible tape lines, tape intersections and stationary cube edges in the left view. Retain the TA fixed-jaw observation as an independent cross-session check. Any fitted correction needs to improve unseen poses in both Sort periods. These captures cannot uniquely determine the left intrinsics, wrist mount and arm zeros together.
