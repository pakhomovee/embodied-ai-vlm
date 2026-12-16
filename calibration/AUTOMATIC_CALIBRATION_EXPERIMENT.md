# Automatic wrist-camera calibration

Run from the repository root with the [simulator graphics setup](../README.md#simulation-smoke-test).

```sh
env -u VIRTUAL_ENV uv run --locked --project experiments/lerobot_kinematics python -m calibration.automatic
```

The experiment uses the two-arm `ta_refined` Sort station with the tabletop cleared. It reads the starting offsets from `calibration/profiles/sim/default.json`, with zeros for missing arms or base translations. Each wrist aims at the black border and corners of six surveyed 38 mm AprilTags placed near the tape. The planner changes reach, viewing angle and height, and selects views that add the most information about the unknown offsets. The simulator records static joint configurations, raw follower readings and wrist RGB. The camera intrinsics, rigid camera mount, target geometry and base orientation are treated as known.

LeRobot forward kinematics predicts the camera pose and the location of the tag corners. The fit minimizes corner reprojection error over 18 views per arm to recover five joint offsets and the XYZ base translation. The eight validation views per arm use distinct joint configurations. For each, OpenCV pose estimation recovers the hand position directly from the wrist image, independently of the joint fit. The report gives the RMS, 95th percentile and maximum 3D position discrepancy in millimetres. Simulator ground truth provides a separate accuracy check.

The script prints the full paths to its outputs.

- `calibration/profiles/sim/automatic.json` stores absolute corrections. Add the first five values in `right_arm` or `left_arm` to the follower degrees before forward kinematics. The sixth entry is zero for the jaw. Add `root_delta_world_mm.right` or `root_delta_world_mm.left` to the nominal base XYZ from the station layout.
- `runs/automatic_calibration/run-*/report.json` stores the validation metrics and camera geometry. The arm subdirectories hold wrist PNGs and JSON records with the commanded joints, detections, raw readback, and reference positions.

The manual panel can load the right-arm correction and preserves the other profile fields when saving.

## Replay in the simulator

From the repository root, open the latest completed standard run.

```sh
./calibration/view_automatic
```

The simulator shows the initial and fitted hand predictions alongside the recorded wrist frame and its detected tag corners. Press Space to pause or play and J/L to step between poses. Drag to look around or Shift-drag to orbit.

## Results

| Arm | Initial wrist RMS | Fitted wrist RMS | Fitted wrist p95 | Fitted simulator RMS |
| --- | ---: | ---: | ---: | ---: |
| Right | 36.52 mm | 0.81 mm | 1.01 mm | 0.06 mm |
| Left | 16.14 mm | 0.82 mm | 1.09 mm | 0.11 mm |

The simulator check used injected encoder and base-position errors. A second run started the right arm at a +20° correction on each joint. The initial scan found no usable views, and the zero-offset recovery scan led to a fitted wrist RMS of 0.83 mm.

A 12-run sweep with seed 20261217 kept the simulated hardware offsets fixed and randomized the starting profile for both arms. Six profiles sampled joint corrections within ±12°, six sampled within ±22°, and all sampled base translations within ±18 mm per axis. All 12 passed after rejecting tags with occluded borders. Across both arms, the held-out wrist RMS went from 18.31–116.04 mm before calibration to 0.81–0.93 mm afterward. Physical hardware remains untested.
