# Phase 3b · Wrist calibration and residuals

[Interactive comparisons](../../runs/wrist-fit/index.html) · [Examples](../../runs/wrist-fit/comparison.jpg) · [Movement evidence](../../runs/wrist-fit/movement.jpg) · [Fit results](../../experiments/records/camera-diagnostic/wrist-lens.json) · [GPU results](../../experiments/records/camera-diagnostic/wrist-render.json)

## Using the candidate

```sh
.venv/bin/python -m scripts.view_ta --task sort --episode 3 --setup station_8490 --wrist-fit
```

Use `setup=station_8490` with `+wrist_fit@setup=sort`, substituting lift or stack for the other tasks. This option includes the previous overhead optics. It also adjusts simulated joint zeros and base translations, so contact trajectories can change. Keep it separate from hardware settings and previous policy benchmarks. The normal viewer runs physics. The comparison page uses measured poses, Phase 3a time offsets and fixed initial cube poses. Neither enables the TA timing profile automatically.

## Why the left view differs

The comparison uses the original demos, with no left checkerboard observations. In the inner Sort calibration split, median left cube outline / finger reference error in pixels was as follows.

| Model | Outline | Finger |
| --- | ---: | ---: |
| Phase 3a | 22.54 | 3.49 |
| Radial wrist optics and mount only | 20.32 | 24.29 |
| Arm corrections only | 16.70 | 3.49 |
| Joint fit with radial lens, arm and finger constraints | 17.16 | 2.61 |
| Same constrained fit with pinhole lens | 17.36 | 3.00 |

The arm-only variant also raised overhead board error from 5.35 to 8.16 px. The selected candidate kept it at 6.35 px on the inner split. Arm calibration explains a meaningful part of the gap. Lens distortion alone cannot explain it. Effective arm and optical corrections can trade off against one another, so the individual physical parameters remain uncertain.

[Overhead mask checks](../../experiments/records/camera-diagnostic/wrist-movement.json) flagged six of 99 left approaches and one of 99 right approaches. The screen required over 150 pixels of the largest color region outside the starting silhouette expanded by six pixels in at least two sampled frames. Occlusion can hide movement and other colored objects can trigger the screen. In Sort 8 the real green cube visibly moved away from its starting outline before the presumed grasp. The replay still uses the starting pose. This creates a large wrist mismatch even with correct optics. The final benchmark keeps this episode. Excluding it only for sensitivity, left median error falls from 42.53 to 29.54 px across the remaining matched views.

In another diagnostic, fitting a constant planar cube translation to early wrist images and applying it to later frames gave a median equivalent shift magnitude of 4.43 mm on the left and 1.83 mm on the right. Left late outline error across episode medians worsened from 13.21 to 15.64 px. A constant per-episode correction is unreliable. These shifts are never passed to the simulator. The remaining errors could include wrist deflection, occlusion, imperfect arm geometry, cube motion and inaccurate initial yaw.

## Model and protocol

The [right checkerboard analysis](ta-session-audit.md) supplies a 1200.5 px focal length and k1 = −0.495. The left model borrows k1 and fits f = 1146.99 px. Both assume square pixels and a centered principal point. The renderer captures a wider pinhole view, then inverts the radial model for each output pixel. RGB and depth use the same coordinates before depth-dependent blur. The right optical intrinsics are shared across tasks. Effective optical poses and arm offsets are fitted by task, with no per-frame camera adjustments. They do not measure changes in the physical mounts.

Fitting uses [Phase 3a](demo-motion.md) measured pose interpolation, cube support distances in 16 directions, top PCB positions, archived fingertip landmarks and parameter regularization. The robust fit reduces the influence of large cube errors. Every third eligible fitting sample is used. Episode indices 1 modulo 5 are reserved for model comparison within the fitting pool. The final fit includes those episodes and excludes indices 3 modulo 5. The latter are the same development benchmark as Phase 3a. Finger landmarks are constraints, not independent test data.

## GPU validation

All 560 previous rows were reproduced with identical baseline error values at the stored precision. Each row represents a camera and target at 24, 18, 12 or 8 frames before a jaw plateau. Values are median / 90th percentile visible patch center errors in 640 × 480 pixels, conditional on detection in all three images. Episode counts compare within-episode medians.

| View | Paired / available | Phase 3a | Phase 3b | Episodes improved |
| --- | ---: | ---: | ---: | ---: |
| Sort left | 78 / 80 | 44.17 / 106.79 | 31.40 / 88.59 | 18 / 20 |
| Sort right | 63 / 80 | 17.39 / 31.63 | 11.99 / 21.29 | 17 / 20 |
| Lift right | 40 / 40 | 14.30 / 39.58 | 13.00 / 25.12 | 5 / 10 |
| Stack right | 80 / 80 | 12.84 / 27.07 | 8.73 / 20.69 | 14 / 20 |
| Sort top | 81 / 160 | 2.96 / 9.85 | 2.70 / 9.98 | 9 / 20 |
| Lift top | 36 / 40 | 1.08 / 2.62 | 1.14 / 2.49 | 3 / 10 |
| Stack top | 74 / 80 | 1.17 / 2.88 | 1.21 / 2.55 | 7 / 20 |

The independent geometric score on excluded poses measures mean absolute outline support error, with a one-sided penalty at cropped edges. Median errors were 24.66 → 20.51 px for Sort left, 8.78 → 6.81 for Sort right, 8.61 → 6.72 for Lift and 8.08 → 6.17 for Stack. The printed cube face, material, focus and white balance still differ. The evaluation covers rasterized observations, with no validation of grasp success, optional path-traced output or live policy performance.

## Reproduction

Use the project environment, original dataset, Phase 1 frame cache and Phase 3a measurements. The GPU runner uses small batches. Keep the JPEGs beside the generated page.

```sh
python -m scripts.wrist_scene_audit
python -m scripts.check_wrist_scene
python -m scripts.fit_wrist_lens
python -m scripts.render_demo_motion --wrist-fit
python -m scripts.report_wrist_lens
python -m unittest tests.test_wrist_lens
```
