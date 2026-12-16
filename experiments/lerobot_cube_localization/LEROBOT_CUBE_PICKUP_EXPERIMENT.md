# LeRobot cube pickup

The fixed camera gives the selected SO-101 a rough search location for each 30 mm cube. Once its wrist camera acquires the cube, at least two accepted wrist views determine its position and yaw. The controller locks that pose in the robot base frame and plans the approach, grip, and lift from it.

## Setup

Use the kinematics experiment environment and the repository's MoltenVK setup on macOS. Run from the repository root.

```sh
uv run --locked --project experiments/lerobot_kinematics python -m experiments.lerobot_cube_localization.pick_up --arm left
```

Use `--arm right` for the right arm, which is the default. The left-arm run reflects the seeded cube positions and yaw across the centerline of the table’s working area. This gives each arm four near targets for overhead grasps and one far target for a side grasp.

Set `MODE`, `SEEDS`, and `TARGET` at the top of `pick_up.py`. The default `MODE = "auto"` selects the overhead approach when the arm can reach the full vertical descent and lift. It selects the side approach for cubes outside that reach. Set `MODE = "safe"` to run only overhead attempts, or set `MODE = "unsafe"` and `TARGET = "red 3"` to force the side approach on the far red cube. Color labels are numbered from the selected arm’s side of the table. With `TARGET = None`, the experiment tests each detection on a fresh copy of the seeded scene.

## Method

Wrist fits use RGB, the calibrated wrist mount, the measured joint angles, and the table plane. Every wrist image fits the cube independently. The first wrist detection must be within 30 mm of the fixed-camera estimate. Subsequent detections must agree with the wrist track within 8 mm, and the median wrist position and yaw are used for planning. The camera backs away for a wider search when the first scan cannot acquire the target.

- **Safe.** Aim the wrist camera down at the cube, roll the wrist in both directions, and take the median of accepted position estimates. Align the jaws with a pair of cube faces, descend vertically with the jaws open, close, and lift.
- **Unsafe.** Point the wrist camera toward the cube, sweep the wrist roll to refine its position, then turn the gripper sideways. Lower to a pregrasp pose short of the cube, approach obliquely from the side, close, and lift.

Success requires the cube's bottom to stay at least 50 mm above the table for 0.5 simulated seconds, with opposing loaded contacts on the two jaws throughout. The simulator's cube pose and contact data provide the score. The planner uses the locked wrist estimate.

If a feasible grasp fails during motion or the scored hold, the experiment resets the seed and tries the next feasible jaw orientation for an overhead grasp or approach angle for a side grasp. Each retry uses the same locked wrist estimate. Results count a target as lifted once one candidate meets the hold criterion.

## Results

In the calibrated TA simulator, automatic mode detected and lifted all 30 cubes per arm across seeds 3, 7, 21, 2, 11, and 42. Each scene had four candidates for a vertical grasp and one far cube that required a side grasp.

| Arm | Overhead lifts | Side lifts | Lowest overhead hold | Lowest side hold |
| --- | ---: | ---: | ---: | ---: |
| Left | 24/24 | 6/6 | 68.3 mm | 68.7 mm |
| Right | 24/24 | 6/6 | 70.6 mm | 68.2 mm |

The overhead wrist views were about 0–7° from vertical. Side grasps used a 65° approach from vertical, reduced to 55° when the camera estimate showed a cube corner facing the arm. Earlier side trials contacted the neighboring cube during a longer approach or lost the pinch during a faster lift. The final path lowers the open hand closer to the target and lifts more slowly.

In seed 3, forcing safe mode lifted the green cube and declined the far red cube as unreachable. Forcing unsafe mode lifted the far red cube. The original localization run still found all five cubes in seed 3. All tests used simulation.

Each arm also lifted all seven targets in forced side mode. Seeds 0 and 1 tested nearly face-aligned cubes, and seeds 26, 39, 45, 48, and 62 tested nearly corner-on cubes.

### Fixed-camera offset check

With wrist-based pose locking, all 15 trials passed on seeds 3, 7, and 21 using the nominal calibration. For seed 3, the fixed-camera calibration was shifted by (+20, −12) mm and (−17, +12) mm along table X and Y, with the wrist calibration unchanged. All ten shifted trials lifted successfully (eight overhead and two side). The locked robot-base XY positions changed by at most 0.2 mm compared with the nominal run, at the logged precision.

All five nearly corner-on side grasps also passed using wrist-only yaw.

### Arm selection check

The original right-side layout put the first red cube about 45 cm from the left base and 22 cm from the right base. On seeds 3, 7, and 21 the left arm could not plan an approach to that cube and lost one blue cube during the lift. The blue cube also obscured the green cube from the left wrist camera. Removing the blue cube in a diagnostic run restored the green cube fit at the same camera pose. The left arm lifted 8/15 with side grasps on the original layout.

On seed 2, the left arm's overhead descent stalled on the green cube. The third jaw orientation achieved a full hold. The right arm lost the far red cube at a 65° approach and held it on the second attempt at 55°.
