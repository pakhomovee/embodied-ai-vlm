# LeRobot cube pickup

The right SO-101 uses the fixed camera to estimate the table-frame position and yaw of each 30 mm cube. Wrist RGB refines the position before the arm closes the jaws and lifts. The grasp planner uses LeRobot forward kinematics and bounded inverse kinematics with the calibrated TA simulator arm and camera mount.

## Setup

Use the kinematics experiment environment and the repository's MoltenVK setup on macOS. Run from the repository root.

```sh
uv run --locked --project experiments/lerobot_kinematics python -m experiments.lerobot_cube_localization.pick_up
```

Set `MODE`, `SEEDS`, and `TARGET` at the top of `pick_up.py`. The default `MODE = "auto"` selects the overhead approach when the arm can reach the full vertical descent and lift. It selects the side approach for cubes outside that reach. Set `MODE = "safe"` to run only overhead attempts, or `MODE = "unsafe"` to force the side approach. Set `TARGET = "red 3"` to select the red detection furthest along table Y on this layout. With `TARGET = None`, the experiment tests each detection on a fresh copy of the seeded scene.

## Method

- **Safe.** Aim the wrist camera down at the cube, roll the wrist in both directions, and take the median of accepted position estimates. Align the jaws with a pair of cube faces, descend vertically with the jaws open, close, and lift.
- **Unsafe.** Point the wrist camera toward the cube, sweep the wrist roll to refine its position, then turn the gripper sideways. Lower to a pregrasp pose short of the cube, approach obliquely from the side, close, and lift.

Success requires the cube's bottom to stay at least 50 mm above the table for 0.5 simulated seconds, with opposing loaded contacts on the two jaws throughout. The simulator's cube pose and contact data provide the score. The planner uses camera estimates.

## Results

In the calibrated TA simulator, automatic mode detected all 30 cubes across seeds 3, 7, 21, 2, 11, and 42. Each scene had four candidates for a vertical grasp and one far cube that required a side grasp.

| Mode | Successful lifts | Lowest cube-bottom height during a scored hold |
| --- | ---: | ---: |
| Safe, overhead | 24/24 | 68.6 mm |
| Unsafe, side | 6/6 | 64.5 mm |

The overhead wrist views were about 0–7° from vertical. Side grasps used a 65° approach from vertical. Earlier side trials contacted the neighboring cube during a longer approach or lost the pinch during a faster lift. The final path lowers the open hand closer to the target and lifts more slowly.

In seed 3, forcing safe mode lifted the green cube and declined the far red cube as unreachable. Forcing unsafe mode lifted the far red cube. The original localization run still found all five cubes in seed 3. All tests used simulation.
