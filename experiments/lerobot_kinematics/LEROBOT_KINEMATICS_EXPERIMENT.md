# LeRobot kinematics interactive experiment

The calibrated TA Lift scene uses LeRobot 0.7.0 inverse kinematics to move the right SO-101 arm. Press 1–4 to select the four inner tape corners of the right arm’s white work area. The gripper points straight down at every corner. Press H to toggle the target between 3.5 cm and 7 cm above the table. The gripper opening stays fixed. If a tape corner is out of reach, the viewer tries targets in 1 cm steps toward the arm along the same side and shows the offset.

Install MoltenVK on macOS as described in the root README, then run from the repository root:

```sh
uv run --project experiments/lerobot_kinematics python -m experiments.lerobot_kinematics.interactive
```

J selects the free-fly camera, K the front camera, and L the right wrist camera. Drag to orbit, Shift-drag to look around, and scroll or use +/- to zoom. WASD and Q/E move the free camera, R recenters it, and Esc exits.

