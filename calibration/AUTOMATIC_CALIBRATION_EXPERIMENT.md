# Automatic wrist-camera calibration

Run from the repository root with the [simulator graphics setup](../README.md#simulation-smoke-test).

```sh
env -u VIRTUAL_ENV uv run --locked --project experiments/lerobot_kinematics python -m calibration.automatic
```

The experiment uses the existing tape grid on the cleared two-arm `ta_refined` Sort station. The calibration reference is the four inside corners at each crossing of the near crossbar and the two interior rails. Their table coordinates come from the station layout and tape width. The camera intrinsics, rigid camera mount and base orientation are treated as known.

Each wrist captures RGB from a range of static poses. OpenCV locates candidate corners and checks that the surrounding tape and tabletop form a complete crossing. The current kinematic estimate associates the crossing and orders its corners. This matters because the two crossings have the same local appearance. The planner starts with `calibration/profiles/sim/default.json` and retries with zero starting offsets if the first scan yields too few usable views.

The fit minimizes corner reprojection error over 18 views per arm to recover five encoder offsets and the XYZ base translation. Eight held-out wrist images give a separate hand position estimate via planar pose estimation. Simulator ground truth is used to check accuracy.

The script prints the full paths to its outputs.

- `calibration/profiles/sim/automatic.json` stores absolute corrections. Add the first five values in `right_arm` or `left_arm` to follower degrees before forward kinematics. The sixth entry is zero for the jaw. Add `root_delta_world_mm.right` or `root_delta_world_mm.left` to the nominal base XYZ from the station layout.
- `runs/automatic_calibration/run-*/report.json` stores the validation metrics and camera geometry. The arm subdirectories contain wrist PNGs and JSON records with the commanded joints, detected corners, raw readback and reference positions.

The manual panel can load the right-arm correction and preserves the other profile fields when saving.

## Replay in the simulator

From the repository root, open the latest completed grid calibration.

```sh
./calibration/view_automatic
```

The simulator shows the initial and fitted hand predictions alongside the recorded wrist frame and detected tape corners. Press Space to pause or play and J/L to step between poses. Drag to look around or Shift-drag to orbit.

## Results

| Arm | Initial wrist RMS | Fitted wrist RMS | Fitted wrist p95 | Fitted simulator RMS |
| --- | ---: | ---: | ---: | ---: |
| Right | 26.22 mm | 2.09 mm | 3.46 mm | 0.05 mm |
| Left | 15.57 mm | 4.01 mm | 7.95 mm | 0.05 mm |

The simulator used injected encoder and base-position errors. The wrist estimate comes from four corners only 18 mm apart, so image noise has more effect on its 3D position than on the multi-view fit.

A second run initialized all five joint offsets on both arms at +20°. Both arms recovered with the zero-offset scan. Fitted wrist RMS was 3.18 mm on the right and 2.27 mm on the left. Physical hardware remains untested.
