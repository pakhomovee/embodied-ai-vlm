# Arm geometry and camera calibration

[Interactive comparison](../../runs/geometry/index.html) · [Overhead views](../../runs/geometry/overhead.jpg) · [Wrist pickups](../../runs/geometry/wrists.jpg) · [Station checker predictions](../../runs/geometry/station.jpg)

**Use the candidate for visual diagnostics.** The top camera now tracks elevated hardware much more closely. The left wrist and contact replay still have large errors. The experiment is opt-in. The original profiles, hardware controls, policy weights and contact settings remain unchanged.

```sh
.venv/bin/python -m scripts.view_ta --setup station_8490 --task sort --episode 43 --geometry
```

Omit `--geometry` for the previous view. The corresponding configuration overrides are `+geometry@setup=sort`, `+geometry@setup=lift` or `+geometry@setup=stack` on a walkthrough profile. The YAML files record effective demo parameters. These are unsuitable for configuring physical robots.

## Phase 0

[Previous measurements](../../experiments/records/camera-diagnostic/geometry-before.csv) · [Candidate measurements](../../experiments/records/camera-diagnostic/geometry-after.csv) · [Parameters, error distributions, SHA-256 checks and replay outcomes](../../experiments/records/camera-diagnostic/geometry.json)

Station 8490 provides 1,490 paired measurement rows per configuration over 50 reserved episodes. Two colors at reset share a top frame. Station 8491 has a separate check on five illustrative episodes. The original archive covers 250 demos. Across 8,212 extracted native frames, 247 episodes contributed usable landmarks, including 2,490 overhead board matches and 2,195 wrist contours. Every fifth episode starting at 3 was excluded from fitting board positions and wrist silhouettes. Previous development inspected this split. The historical fingertip references are fitting data. Treat this as internal regression evidence.

The viewer has 165 matched samples, each available as native, pass-through and example policy images. The simulator method `env.inspect_images()` acquires one set of images without advancing physics. The resulting `raw_camera` is native RGB including simulated optics and sensor response. The optional `prepare_bgr` callback accepts the console signature. The default `console_image` is an independent pass-through copy because the deployment transforms were unverified. The default `policy_input` is area-resized CHW uint8 at 192 × 144. The adapter can be replaced to inspect a particular policy. The viewer enlarges this example for comparison and always reports native metrics. No correction was inferred from the console defaults. See the [console audit](console-replay-plan.md).

## Phase 1

The previous top projection fit the table well while misplacing objects above it. A trial that allowed the physical camera boards to move hit a 20 mm bound. That correction was rejected. The accepted diagnostic model keeps the CAD board fixed and changes the virtual center of projection while preserving rays' intersections with the 15 mm cube-center plane. This changes parallax at other heights. The same transform is used for sensor rendering, simulated table back-projection and training point labels. The fitted virtual eye is 92.6 mm lower for Lift, 96.5 mm lower for Stack and 91.3 mm lower for Sort. This effective projection can absorb errors in optics, image processing or robot dimensions. It does not measure a physical change to the camera height. The December station uses a separate calibration.

The overhead detector rectifies around the baseline projected gripper board, searches multiple sizes of three fitting templates and excludes low-confidence or clipped matches. It can miss large displacements and is sensitive to cable occlusion. The fit uses the detected board centers, then adjusts each arm's base translation, joint zeros, wrist optical translation, orientation and focal length. Additional constraints come from the archived fingertip landmarks, jaw closure geometry and projected 30 mm cube outlines before contact. The two Sort sessions share a fit per side. The [Lift](../../configs/geometry/lift.yaml), [Stack](../../configs/geometry/stack.yaml) and [Sort](../../configs/geometry/sort.yaml) fits are task-specific. Some base and joint parameters reached bounds. Link lengths, axes, physical board dimensions and joint spans remain at their reference values because they could not be separated reliably from the other parameters. [Walkthrough measurements](station-audit.md) do not support one consistent change of scale.

### Excluded overhead board centers

| Arm | Matched frames | Median error in px, previous → candidate | 90th percentile in px |
|---|---:|---:|---:|
| Lift right | 86 | 18.21 → 3.62 | 34.08 → 7.61 |
| Stack right | 191 | 19.10 → 3.07 | 32.59 → 7.27 |
| Sort right | 115 | 28.53 → 6.59 | 38.55 → 14.24 |
| Sort left | 124 | 29.50 → 6.87 | 39.92 → 23.91 |

These measure predicted board centers using recorded arm positions. The wrist cube silhouette measure is the mean absolute support error over 16 directions, with one-sided penalties at cropped edges. Median silhouette errors on excluded samples were 9.72 → 8.75 px for Lift, 8.31 → 7.90 for Stack, 12.97 → 9.21 for Sort right and 27.93 → 21.74 for Sort left. The fitted focal lengths are 1211.9, 1199.5, 1201.8 and 1140.0 px respectively. Principal point and radial distortion in demo wrist renders remain unchanged.

### Full replay with physics

Each measurement below is the median distance between the largest matching color patch centers in native pixels. Only mutually detected frames count. Top occlusion is common. Approach covers 24, 18, 12 and 8 frames before the recorded jaw plateau. Pickup is two frames after onset. The last sample is eight frames after onset. A plateau is a timing proxy.

| Task | Top during motion | Wrist approach | Wrist pickup | Wrist at +8 |
|---|---:|---:|---:|---:|
| Lift | 2.44 → 1.36 (48/60) | 18.96 → 18.14 | 17.79 → 19.02 | 14.32 → 15.66 |
| Stack | 2.85 → 1.65 (100/120) | 16.21 → 10.53 | 17.72 → 22.96 | 14.67 → 22.20 |
| Sort right | 5.91 → 2.96 (84/240, both sides) | 21.71 → 22.13 | 24.66 → 21.97 | 22.89 → 17.95 |
| Sort left | Shared top | 39.73 → 35.36 | 60.61 → 58.51 | 40.89 → 48.24 |

At reset the top error changed from 1.11 to 0.75 px for Lift, 0.97 to 0.68 for Stack and 1.84 to 2.30 for Sort. Preserving the 15 mm plane does not preserve the appearance of all cube faces. Full-frame mean channel error during top-view motion changed from 18.35 to 17.99 for Lift, 19.31 to 20.33 for Stack and 30.46 to 26.52 for Sort. The cable paths, shadows, lettering and cube face identity remain visibly different.

In the original four wrist examples the absolute central top-edge errors changed from 67 to 45 px (Sort 43 right), 91 to 45 (43 left), 41 to 5 (68 right) and 49 to 22 (68 left). A close edge in one frame cannot establish a correct grasp. With full contact replay the simulator scored 42/50 against the previous fixture's 42/50. Stack 98 changed from success to failure and Sort 23 changed from failure to success. These are simulation outcomes, not hardware verdicts. The change in geometry affects contact even with identical dynamics parameters.

### Jaw and station checks

The mesh-based inner X separation near the last 10 mm of the fingertips at median recorded pickup openings was approximately 29.0, 30.1, 28.2 and 30.0 mm for Lift right, Stack right, Sort right and Sort left. This is a geometric proxy with compliance and contact depth unknown. I retained the original percentage maps. The 2.86% left reading in the station checker capture cannot safely be equated to the roughly 15% left reading in the policy runs.

The [December audit](ta-session-audit.md) located the sheet in 13 paired captures. Five representative captures from three posture groups provide 43 right-wrist corners. Approximate manually marked overhead PCB corners are aligned to the shared tape reference. The station solver fits a shared lens per training fold, joint zeros, root and wrist transform. Entire posture groups are excluded together. We explored several relative weights for the two views, so these are development estimates.

| Capture | Original demo prior | Prior station rigid fit, excluded | New joint and mount fit, excluded |
|---|---:|---:|---:|
| 16:36:09 | 59.8 | 46.7 | 47.8 |
| 16:36:45 | 57.0 | 43.5 | 49.2 |
| 16:39:58 | 69.4 | 25.7 | 15.6 |
| 16:40:23 | 71.1 | 53.1 | 51.5 |
| 16:44:18 | 72.7 | 53.7 | 52.1 |

The experimental December candidate remains offline. In particular, two early captures regressed against the previous rigid fit. The deployment left wrist lacks a checker observation. The left-arm fit therefore relies on Sort demos and historical finger references. Actual station lens centers, optical distortion, joint backlash and absolute link geometry remain unresolved. No timing changes, policy training, exposure tuning or physics tuning were applied.

## Reproduce

Run from the repository root with the archived demos, station ZIP, local geometry fixtures and SAPIEN graphics. The final reporting command regenerates the comparison files and CSV snapshots.

```sh
.venv/bin/python -m scripts.geometry_samples
.venv/bin/python -m scripts.geometry_fit
.venv/bin/python -m scripts.fit_arm_geometry
.venv/bin/python -m scripts.fit_station_geometry
.venv/bin/python -m scripts.validate_arm_geometry
.venv/bin/python -m scripts.validate_arm_geometry --profile station_8491 --examples
.venv/bin/python -m scripts.geometry_outcomes
.venv/bin/python -m scripts.report_arm_geometry
```
