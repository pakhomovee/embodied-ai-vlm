# Track 1 real-world tasks and evaluation

Based on the [Track 1 real-world handout](track1_realworld_details.pdf) and the [robot console’s submission interface](../guidance/track1_robot_console/README.md#submission-interface).

## Lab setup

All real-robot tests use a shared tabletop station with two SO-101 follower arms for manipulation, two leader arms for teleoperation, a front RGB camera, and one RGB camera on each follower’s wrist. The tabletop has left, middle, and right zones, viewed from the followers. The tasks use red and green 3 cm cubes from a block set with letters, numbers, and symbols printed on opposite faces.

## Tasks and success criteria

| Task | Starting setup | Required outcome |
| --- | --- | --- |
| Lift | One red cube in the right zone | Use the right arm to grasp the cube and raise it at least **5 cm** above the tabletop. |
| Stack | One red and one green cube in the right zone | Use the right arm to place the red cube centrally and stably on top of the green cube. |
| Sort | One red and one green cube in the middle zone | Use both arms to move the cubes into their respective outer zones. Both cubes must end up in their designated zones. |

**Sort destination ambiguity.** The completed layout in Figure 6 shows green on the left and red on the right. The legend assigns the colors in reverse, and the written criteria refer only to designated zones. Confirm the expected mapping with the TAs before evaluation.

## Real-robot policy interface

The lab station has two SO-101 followers. The console connects only to the follower or followers needed for the selected task. Lift and Stack require the right follower. Sort requires both.

| Task | Console mode | Policy observation | Command per step |
| --- | --- | --- | --- |
| Lift | `single_arm` | `front` and `wrist` (right wrist) RGB, `right_arm` joint state, task prompt | 6 right-arm targets |
| Stack | `single_arm` | `front` and `wrist` (right wrist) RGB, `right_arm` joint state, task prompt | 6 right-arm targets |
| Sort | `dual_arm` | `front`, `left_wrist`, and `right_wrist` RGB, both arms’ joint states, task prompt | 12 targets, left arm first, then right |

All three tasks use the same policy API. The handout specifies `get_actions(observation)` and an optional `reset()` between trials. The console also accepts `get_action(observation)` and supports one target vector or a sequence of target vectors. Camera frames are 640 × 480 RGB, and `arm` is an alias for the measured `right_arm` state.

The real robot accepts only absolute joint-position targets. Each arm uses the following order. The first five values are in degrees and the last is gripper opening in percent.

```text
[shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper]
```

The course reference package includes a [policy interface example](../guidance/track1_details/track1_reference_scripts/scripts/dummy_eval.py) and robot and camera examples. [Console connection code](../guidance/track1_robot_console/scripts/robot_console.py#L420)

## Demonstrations and simulation

- The LeRobot-format dataset contains **250 demonstrations**. Lift has 50, Stack has 100, and Sort has 100.
- Simulation can use any control method and may approximate the lab setup. The front camera has noticeable lens distortion, which matters if you want simulated views to resemble lab observations.
- The course permits training entirely on real demonstrations. Detailed visual matching is optional for a basic submission and can support sim-to-real experiments.

## On-site evaluation and course dates

Each team gets one on-site session of about **30 minutes** before the final report. The handout tentatively schedules testing for Week 14. The intended host is a Thunderobot Mix Mini PC with an Intel Core i9-13900H, an RTX 4070 with 8 GB VRAM, and 32 GB RAM. Teams planning to use their own machine for final testing should contact the TAs in advance.

| Milestone | Date listed in the handout |
| --- | --- |
| Mid-term written report | December 2, 2026 |
| On-site real-robot test | Week 14, tentative |
| In-class presentation | December 30, 2026 |
| Final written report | January 6, 2027 |
