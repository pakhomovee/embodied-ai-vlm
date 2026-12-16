# LeRobot kinematics interactive experiment

The calibrated TA Lift scene uses LeRobot 0.7.0 inverse kinematics to move the right SO-101 arm. Press 1–4 to select the corners of a 6 cm square. The gripper points straight down at every corner. Press H to toggle the target between 3.5 cm and 7 cm above the table. The gripper opening stays fixed.

Install MoltenVK on macOS as described in the root README, then run from the repository root:

```sh
uv run --project experiments/lerobot_kinematics python -m experiments.lerobot_kinematics.interactive
```

J selects the free-fly camera, K the front camera, and L the right wrist camera. Drag to orbit, Shift-drag to look around, and scroll or use +/- to zoom. WASD and Q/E move the free camera, R recenters it, and Esc exits.

## Results

In the seeded Lift scene, all eight corner and height combinations settled within 2.7 mm of their targets and within 0.9° of vertical, measured using forward kinematics after two simulated seconds per target.
