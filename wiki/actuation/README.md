# Follower actuation

The real robot accepts absolute joint-position targets. Per arm, the order is shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll (all degrees), then gripper opening (percent). Lift and Stack use six values. Sort uses twelve, left arm first. Simulation permits other internal controllers, including IK or motion planning for trajectory collection. [Control specification, §3.2](../../guidance/track1_details/track1_realworld_details.pdf)

[Drive settings and console starting poses](../../configs/actuation/follower.yaml) · [Base mounting datums](../simulation/station.md)

| Hydra key | Meaning |
|---|---|
| `setup.arm.urdf` | SO-101 description path relative to the repository root. |
| `setup.arm.joints` | URDF joint names corresponding in order to the five arm entries in each home-angle vector. |
| `setup.arm.gripper_joint` | URDF joint whose limits define the gripper opening range. |
| `setup.arm.right_home_deg` | Right follower’s absolute initial joint targets in degrees, in joints order. |
| `setup.arm.left_home_deg` | Parked left follower’s initial joint targets in the same order. |
| `setup.arm.right_open_pct` | Initial right gripper opening as a percentage of the URDF joint range. |
| `setup.arm.left_open_pct` | Initial left gripper opening as a percentage of the same range. |
| `setup.arm.stiffness` | Proportional drive gain passed to each active revolute joint. |
| `setup.arm.damping` | Velocity damping gain for each driven joint. |
| `setup.arm.force_limit` | Maximum drive torque per revolute joint, in newton metres. |

Manual Lift and Stack collection starts command history from the first measured state. Before each simulation step, the recorder converts the operator request to an issued command that can be recovered exactly from its float32 BC label and the previous command. It logs both targets and uses the applied one for the next step. Scripted reference trajectories and dual-arm Sort retain their own command paths.

The chunk actor predicts 30 absolute targets. Only the next five proposals are used. Apply the limiter to each in sequence against the last issued command, including across replans. Training verifies this command history exactly for every prepared LeRobot episode.

The Lift and Stack actor normalizes absolute joint targets for learning. The shared `JointTargets` adapter decodes each proposal, limits its change from the previous issued target and clips it to the configured per-joint bounds. Arm bounds are in degrees and the gripper uses opening percent. The learner, simulator evaluator and console inference use the same settings. The training settings include provisional per-command limits at 30 Hz. Confirm follower-specific safe bounds, gripper zero and span, and usable slew at the measured console rate before hardware use. [Target adapter](../../src/so101/actuator/targets.py) · [Target configuration](../../configs/training.yaml) · [Real and simulated action coverage](../data/README.md#how-the-real-recordings-will-be-used)
