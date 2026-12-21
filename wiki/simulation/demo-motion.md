# Phase 3a · Timing and camera alignment in the original demonstrations

[Interactive GPU comparisons](../../runs/demo-motion/index.html) · [Motion fits and ablations](../../experiments/records/camera-diagnostic/demo-motion.json) · [Rendered cube errors](../../experiments/records/camera-diagnostic/demo-render.json)

## Interpretation

For image index *t*, evaluate the measured joint trajectory at *t + offset*. Positive means a later row of the archive. One frame is 33.33 ms. This offline operation is unsuitable for a causal policy. Keep the [TA host timing schedules](camera-timing.md) separate. The archive timestamps match frame index divided by 30 to within a microsecond across 67,343 rows. They give no independent exposure clock.

| Task | Top | Left wrist | Right wrist |
| --- | ---: | ---: | ---: |
| Sort | +0.4 frames | 0.0 | −0.1 |
| Lift | +0.4 | unavailable | −0.1 |
| Stack | +0.5 | unavailable | −0.1 |

The timing search uses 0.1-frame steps, so the millisecond conversion has limited precision. For Sort the middle half of individual training episode optima spans +0.3 to +0.6 frames overhead, −0.1 to +0.1 left, and −0.4 to +0.1 right. A zero estimate does not establish synchronization. Overhead fits for the two Sort station periods were +0.5 and +0.4. The corresponding left estimates were both zero and the right estimates were −0.1 and −0.2.

The Sort overhead motion loss fell 15.69% on excluded episodes. Left wrist loss was unchanged and right wrist loss rose 0.95%. The right wrist shift is weak evidence. Lift and Stack overhead losses fell 23.64% and 21.50% respectively. The right wrist losses fell only about 2% in those tasks.

## What was measured

1. Decode the native LeRobot videos in episode order. Use measured observation.state angles, with the archived six-joint slice for each side. The jaw plateau selects a window. The top view uses template detections of the moving PCB from 50 frames before to 25 after that event. A score of at least 0.60 is required. Wrist measurements use the red or green outline from 50 through 8 frames before the plateau, with at least 5,000 square pixels of visible color. The assumed stationary cube has a 30 mm edge and its archived initial pose. Early contact, clipping, occlusion and imprecise initial poses can bias the fit.
2. Keep the Phase 1 split. Episode indices congruent to 3 modulo 5 are excluded from parameter estimation. The same benchmark has been inspected during development. Treat this as a diagnostic evaluation. Some episodes lack usable motion or landmarks. The overhead detector uses a pose-guided search, so large displacements can be missed.
3. Sweep −4 to +4 frames, interpolating measured angles. Compare changes in residuals over three frames to reduce constant spatial bias. Use a robust log loss, with overhead errors in normalized rays scaled by 570 and wrist errors in 16 silhouette support directions. Omit cropped directions at either endpoint. Repeat with one and five frames. Bootstrap whole training episodes 500 times. The intervals in the JSON quantify sampling variation conditional on this model and grid.
4. Freeze the timing estimates. Refit the top effective optical center while keeping the 15 mm tabletop reference plane projection fixed. Refit wrist optical translation, orientation and focal length with regularization toward Phase 1 and existing finger landmarks. Arm geometry, mounts, principal points, distortion, initial cube poses and contact parameters stay fixed. These task-specific optical corrections can absorb residual pose error. They do not establish different physical mounts or identify the true lens.
5. For the GPU comparison use recorded poses, independently at each camera time. Keep cubes at the initial poses and sample 24, 18, 12 and 8 frames before each plateau. Measure the largest matching color patch centroid on raw images before JPEG export. Count only triplets detected in all three images. Different wrist and top samples can show different moments. This comparison excludes contact dynamics and policy inference.

## Geometric residuals

Each cell gives the median and 90th percentile in native pixels. Overhead measures board-center distance. Wrist measures the average absolute cube outline support error, counting only undercoverage in cropped directions. Each row uses the same samples throughout.

| View | Samples | Phase 1 | Timing only | Optics only | Both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sort top | 897 | 6.83 / 17.31 | 7.00 / 14.23 | 7.22 / 16.57 | 7.20 / 14.48 |
| Sort left | 583 | 24.88 / 67.89 | 24.88 / 67.89 | 24.66 / 67.66 | 24.66 / 67.66 |
| Sort right | 310 | 9.30 / 19.32 | 8.99 / 18.41 | 8.99 / 18.93 | 8.78 / 18.50 |
| Lift top | 400 | 4.11 / 8.03 | 2.97 / 7.19 | 3.86 / 7.99 | 2.67 / 6.98 |
| Lift right | 369 | 9.56 / 19.46 | 9.46 / 19.68 | 8.50 / 18.16 | 8.61 / 18.21 |
| Stack top | 950 | 4.15 / 8.62 | 3.23 / 8.52 | 4.00 / 8.07 | 2.68 / 7.46 |
| Stack right | 804 | 8.80 / 20.40 | 8.98 / 20.16 | 8.15 / 18.88 | 8.08 / 18.63 |

A separate Sort sensitivity check fitted each arm's motion in the same overhead video. Right preferred +0.2 frames and left preferred +0.6. Using those two effective pose times with Phase 1 optics produced 6.92 / 13.72 px, and refitting the viewpoint produced 7.20 / 14.04 px. Sequential joint reads, different visible trajectory portions, projection bias and tracking errors could contribute. The comparison viewer retains one offset per camera.

## Reproduction

From the repository root in the project environment, use the original dataset and Phase 1 calibration assets. If the native frame cache is absent, first run `python -m scripts.geometry_samples`.

```sh
python -m scripts.demo_motion_samples
python -m scripts.fit_demo_motion
python -m scripts.render_demo_motion
python -m scripts.report_demo_motion
python -m unittest tests.test_demo_motion
```

The GPU script uses separate processes for small batches to limit graphics resource use. Keep the generated JPEGs alongside index.html. The `+demo_motion@setup=sort` override on station_8490 loads only optical parameters. The offline render script applies the offsets from demo-motion.json. The opt-in candidate leaves baseline replay and policy settings unchanged.

## GPU cube localization check

The rendered patch centroid and geometric silhouette measure different features. Partial visibility can shift the centroid substantially. Values are median / 90th percentile in pixels. The counts show how many of the 560 comparison samples had usable detections in all three images.

| View | Paired / available | Phase 1 | Phase 3a |
| --- | ---: | ---: | ---: |
| Sort top | 81 / 160 | 2.89 / 8.26 | 2.96 / 9.85 |
| Sort left | 78 / 80 | 44.62 / 106.81 | 44.17 / 106.79 |
| Sort right | 63 / 80 | 18.52 / 32.33 | 17.39 / 31.63 |
| Lift top | 36 / 40 | 1.17 / 2.74 | 1.08 / 2.62 |
| Lift right | 40 / 40 | 13.66 / 41.03 | 14.30 / 39.58 |
| Stack top | 74 / 80 | 1.30 / 3.44 | 1.17 / 2.88 |
| Stack right | 80 / 80 | 13.00 / 28.27 | 12.84 / 27.07 |

Keep the candidate experimental. Sort overhead and Lift wrist median errors regressed. The left wrist retains large residuals even with the estimated timing. Check cube pose and lens projection against visibility and image radius before attributing these errors to timing.
