# Camera alignment for cube localization

[Full-frame top and wrist rendering results](sensor-render.md)

[Compare the top poses and wrist views](station-views.html) · [Paired measurements](../../runs/policy-cameras/summary.json) · [Earlier camera audit](station-audit.md)

The two walkthrough setups now use the [cube-aligned top positions](../../configs/top_alignment/cubes.yaml). The prior tape fit is available with the Hydra override `top_alignment@setup=archive` or `archive_top=True` in `scripts.replay_ta_fixed.replay_env`. Other setup families and real camera controls are unchanged. The policy weights and preprocessing are unchanged.

## Before the arms move

Each profile was checked against the same 50 reserved recordings, with 90 visible cube centers. The native 640 × 480 measurement is the distance between the largest matching color patch centroids in the recorded and simulated images. All 90 pairs were measurable on both profiles. Values are original → current in pixels.

| Recorded task | Centers | 8490 median | 8491 median |
|---|---:|---:|---:|
| Lift red | 10 | 1.34 → 0.45 | 1.35 → 0.44 |
| Stack red | 20 | 1.52 → 0.55 | 1.39 → 0.51 |
| Stack green | 20 | 1.36 → 0.47 | 1.25 → 0.40 |
| Sort A red | 10 | 1.97 → 1.21 | 1.92 → 1.10 |
| Sort A green | 10 | 1.98 → 1.33 | 1.86 → 1.29 |
| Sort B red | 10 | 2.21 → 1.53 | 2.15 → 1.54 |
| Sort B green | 10 | 2.02 → 1.09 | 2.02 → 0.94 |
| **Overall median** | **90** | **1.64 → 0.73** | **1.59 → 0.66** |
| Overall 90th percentile | 90 | 2.50 → 1.62 | 2.47 → 1.64 |

74 of 90 centers on 8490 and 75 of 90 on 8491 moved closer. Converting both pixels through the same simulator ray map onto the 15 mm cube-center plane gives median separations of 0.58 and 0.52 mm. These are equivalent image distances. Physical placement accuracy remains unknown. Starting cube poses were themselves estimated using the archive images. This comparison checks reproduction of the policy's input and cannot establish absolute pose or policy success. Previous calibration work used this split, so it is an internal check.

The fit uses frame zero on 8490, excluding episode IDs congruent to 3 modulo 5. For each of the three recording sessions it takes the median difference between simulated and observed rays intersected with the cube-center plane. The center shifts are 1.25 mm for Lift/Stack, 1.44 mm for Sort A and 1.46 mm for Sort B. The two profiles share these corrections. Heights, orientation, field of view, front distortion, arm and wrist geometry, physics and starting positions stay fixed. Training projections consume the same camera config as the renderer.

The trial also remeasured tape at reset. Interior median center error rose from 1.25 to 1.50 px and outer error rose from 4.13 to 4.50 px. Only 30 of 300 outer scanlines had matching edges. The default prioritizes visible cube centers over tape. In the interactive comparison, choose **Original** to see the older view. The camera fit moves the simulated scene by a small fraction of a cube width.

## Wrist result and next calibration

The wrist trial used all 100 Sort episodes with the established split. The static check sets the two arms to measured joint readings, holds cubes at their starting poses, and samples each available grasp from 24 ticks before to two ticks after the jaw plateau starts. Earlier contact and a cube moved by the other arm can invalidate the stationary assumption. Only samples at least eight ticks before the plateau contribute to the static fit. Two samples from dynamic replay, 18 ticks before and two ticks after, provide the other observations. The fit pools the two sessions, estimates one angular correction per side and leaves focal length and optical center fixed.

The left candidate aimed the image about 17 px right and 14 px up. On 8490, the median green center error at pickup grew from 66.39 to 76.04 px in A and 51.14 to 62.69 px in B. On 8491 it grew from 66.55 to 75.83 px in A and 51.21 to 62.81 px in B. Each comparison used ten paired images. The right candidate helped the approach but increased the Sort B pickup error from 25.61 to 34.75 px on 8490 and from 25.60 to 33.56 px on 8491. Both candidate wrist changes were rejected. The interactive page uses the retained wrist settings for both top poses.

A useful next measurement is a rigid calibration target fixed to the table, visible from both top and wrist cameras at multiple known heights, arm rotations and distances. Record native frames, camera controls, timestamped encoder states and a stationary jaw reference. Fit a shared transform per physical wrist and check target reprojection, fingertip edges and cube visibility separately. This isolates camera pose from arm tracking and cube motion. Evaluating a trained policy on matched observations and fresh closed-loop trials remains outstanding.

## Reproduction

The [earlier audit commands](station-audit.md#reproduce) generate the original camera metrics and tape scans with `--archive-top`. Use those frozen files as the baseline. From the project root run the following with the local LeRobot archive and SAPIEN graphics support.

```sh
.venv/bin/python -m scripts.policy_camera_samples
.venv/bin/python -m scripts.fit_policy_cameras
for station in station_8490 station_8491; do
  .venv/bin/python -m scripts.validate_policy_cameras --setup "$station"
  for task in lift stack sort; do
    .venv/bin/python -m scripts.check_policy_resets "$station" "$task"
  done
done
.venv/bin/python -m scripts.report_policy_cameras
.venv/bin/python -m scripts.check_station_views
```

The trial file under `runs/policy-cameras/fit.json` includes the rejected wrist settings. Only its top poses are in the active configuration. The report separates trial measurements from a second reset render using the deployed configuration. Static samples are cached by station and episode. Regenerate them in a fresh output directory after changing fixtures or wrist calibration.

For backprojection, `table_points(..., rendered=True)` follows the renderer's outer-ray continuation. The default uses the original iterative real-lens model, supporting both OpenCV 4 and 5. The outermost real rays still need a physical target check.
