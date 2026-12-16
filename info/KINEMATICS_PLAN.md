# SO-101 kinematics plan

Build a code-only policy using RGB images and measured joints. Start with Lift, then Stack and dual-arm Sort.

| Step | Libraries | Approach |
|---|---|---|
| Arm geometry | `lerobot[kinematics]==0.7.0` (Placo), NumPy | Load the TA URDF. Use forward kinematics to locate the gripper and wrist camera from measured joints. |
| Calibration | OpenCV, SciPy | Undistort images. Fit camera and arm base transforms using known table landmarks and gripper observations across several poses. |
| Cube detection | OpenCV, NumPy | Segment colors in HSV, fit top-face contours and project onto the known cube-top plane to estimate position and yaw. |
| Motion planning | LeRobot IK, NumPy | Solve approach, grasp, lift and placement waypoints from the current joints. Prioritize position and allow orientation error for the five-axis arm. |
| Execution | Python state machine, `guidance/track1_robot_console` | Check reachability, clearance and joint limits. Return one bounded absolute target per observation. Use wrist images to refine alignment before grasping. |
| Validation | SAPIEN (`ta_refined`) | Compare predicted and simulated gripper poses, then measure task success under varied cube placements and calibration errors. Keep simulator ground truth out of the policy. |

Each arm takes five angles in degrees and gripper opening in percent. Sort sends the left arm first.
