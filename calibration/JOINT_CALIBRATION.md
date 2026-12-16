# SO-101 manual joint calibration

For a two-arm wrist-camera fit in the TA simulator, see the [automatic calibration experiment](AUTOMATIC_CALIBRATION_EXPERIMENT.md).

Practice matching a right follower to the URDF with a fixed hidden encoder bias. From the repository root, use Python 3.12 with Tk and the same Vulkan setup as the LeRobot viewer.

```sh
python3 calibration/run.py
```

Use **Save as** to copy the selected profile. Choose a pose and inspect the arm from several angles. Drag to orbit, press J/K/L for free, front or wrist view and Esc to quit. Front keeps the upper arm and forearm level and points the gripper straight ahead. Square, Left and Right keep the upper arm upright, forearm level and gripper pointing down. Square centers pan and roll. Left and Right rotate them by opposing 90° angles. Vertical points the whole arm straight up. Folded keeps the forearm level and gripper up. Its upper arm slopes 15° above horizontal because a fully flat fold exceeds joint travel.

**Reported** shows raw follower degrees. **Position (link)** uses upper arm elevation from horizontal and elbow and wrist bends from straight. Positive bends point down. The viewer converts these to URDF angles using link geometry. Both sets of ± buttons move the arm immediately. **Offset** changes the absolute correction and atomically saves the active profile in the panel process. The command is the converted URDF angle minus offset. Adjust one joint at a time, starting at the base. Hold cancels the current move. Profile changes hold until another adjustment or pose selection. The gripper stays fixed.

Profiles live under `calibration/profiles/sim/` and `calibration/profiles/real/`. The `right_arm` array contains pan, lift, elbow, wrist flex, roll and a zero jaw correction. The base translation is saved as `root_delta_world_mm.right` in X, Y, Z order, using the same format as automatic calibration. Profiles without a base translation load at zero.

Select **perfect** in the simulator's profile dropdown to load the known encoder corrections and nominal base position for the practice scene. Keep its joint offsets as loaded so they cancel the simulated encoder bias. A zero-offset profile leaves that bias visible.

## TA console

Use the console environment with Tk and `lerobot[kinematics]==0.7.0`. Keep the repository layout for the URDF and meshes. Select `calibration/manual.py` in degree mode for Lift or Stack. The panel starts on the first action callback. Confirm clearance with the operator before each move. The controller interpolates joint targets at up to 36°/s and checks gripper height with LeRobot forward kinematics. It has no full collision planner. Stop the console before switching policies.

To replace the right arm B values in `console/mt06_b/dummy_eval.py`, set the following before starting the console with the evaluation policy. Without it the original B values remain active.

```sh
export SO101_JOINT_PROFILE="$PWD/calibration/profiles/real/default.json"
```

## Verification

```sh
env -u VIRTUAL_ENV uv run --project experiments/lerobot_kinematics python -m calibration.check
```

The six joint poses and six tape references settled within 0.1° of the expected simulated angles with zero and known corrections. Practice disables arm gravity to isolate encoder bias from sag. The two windows were smoke-tested on macOS. Physical hardware remains untested.

## Tape alignment

After calibrating the joints, clear both tape lines. Each reference aligns the inside face of the fixed jaw with the tape and aims the jaw straight down with its tip 10 mm above the tabletop. Check the inner face against the tape from above and the tip-to-table gap from the side.

- **Front line (X)** offers Right, Center, and Left on the crossbar nearest the right follower. Right and Left are 40 mm from Center. Positive X represents a base farther from the table's near edge.
- **Middle line (Y)** turns the jaw 90° left and offers Near, Center, and Far along the rail between the right and middle work areas. Near and Far are 25 mm from Center. Positive Y represents a base farther left.
- **Z** uses the 10 mm gap at any of the six positions. Positive Z represents a higher base.

Use **Base offset** to adjust the estimated base translation in millimetres. If a tape reference is selected, the panel immediately re-aims it using the new estimate and saves the profile. Otherwise the new estimate applies the next time you select a tape reference. The degree-mode evaluation adapter reads the joint corrections.

Simulation checks commanded physical angles against SAPIEN joint limits using the hidden bias. On hardware, the six tape buttons use a nominal 9 mm tabletop limit for the fixed jaw during the move. Other moves use the 45 mm base-relative tool-frame limit.
