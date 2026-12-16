# LeRobot cube localization

The right SO-101 locates red, green, and blue cubes from the fixed overhead camera in the calibrated TA simulator. The scene has five cubes, including three red cubes and two cubes in the middle zone. The arm aims its wrist camera at each cube and tries to hover over it. If the hover or wrist sweep is unreachable, the arm searches for a closer aiming pose and rolls the wrist from there. Each accepted wrist image updates the target for the next move.

## Setup

Use the same LeRobot environment and macOS MoltenVK setup as the kinematics experiment. Run from the repository root.

```sh
uv run --project experiments/lerobot_kinematics --with scipy python -m experiments.lerobot_cube_localization.localize
```

The overhead and wrist windows mark the estimated cube center. Press Esc during the scan or any key to dismiss the final view. Ctrl+C in the launching terminal stops the run and closes both windows. Set `SHOW_WINDOWS = False` in `localize.py` for a console-only run. The script keeps the gripper opening fixed. Cube positions and yaw vary with `SEED`.

## Method

The detector estimates white balance from nearly neutral surfaces in each frame. OpenCV then segments by hue and saturation with a low brightness floor, so shaded faces can still contribute to a contour. Morphological opening and closing clean each mask. The detector fits the contour to the projected silhouette of a 3 cm cube sitting flat on the table. It uses RGB, calibrated pinhole camera poses, and the known cube size and table plane. The simulator names its fixed overhead camera `front` and the arm-mounted camera `wrist`. The script captures their pinhole RGB buffers before the simulator's lens effects.

Each separated color contour can produce a target. Wrist fits are matched to the selected cube by their calibrated tabletop position relative to its initial overhead detection. Clipped or poorly fitting contours are rejected. The controller takes the median of accepted wrist estimates and replans with LeRobot forward kinematics and a bounded IK solve. The hover target is 95 mm above the table, about 65 mm above the cube top. Both scan modes request wrist offsets of 0°, +20°, −20°, and back to 0°. Simulator cube poses are used to score localization and measure drift.

## Results

Simulation runs with seeds 3, 7, and 21 detected all 15 cubes from overhead, including 9 red cubes and 6 cubes in the middle zone. All 75 wrist observations were accepted. In each run, four cubes completed an overhead hover sweep and the far middle cube completed a pointing sweep.

| Metric | Observed result |
| --- | --- |
| Initial overhead XY error against simulator | 0.1–0.8 mm |
| Final wrist XY error after a hover scan | 0.0–0.1 mm, rounded to 0.1 mm |
| Final wrist XY error after a pointing scan | 0.5–0.6 mm |
| Tip offset from the estimated center during hover | 1.0–1.4 mm |
| Wrist roll span during a pointing scan | About 36° |

These measurements cover separated, flat cubes in calibrated simulation. Touching cubes of the same color can merge into one contour.

### Lighting checks

At seed 3, the default light and four alternative configurations (opposite direction, grazing from either side, and backlighting) each yielded five overhead detections and 25 accepted wrist views. The alternate configurations also used less ambient fill. Maximum horizontal error across the five runs was 0.6 mm for both the overhead and final wrist estimates, at the reported precision.

An image-only check on the default overhead frame recovered all five cubes at 20%, 50%, and 150% RGB gain and under warm and cool channel shifts. These tests used simulated images of the station, whose neutral surfaces provide the white-balance reference.
