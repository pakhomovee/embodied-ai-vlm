# SO-101 simulation

We will start with **Lift in SAPIEN**. The first scene needs one SO-101 follower, a flat tabletop with boundary markings, a red 3 cm cube, and front and wrist RGB cameras. The same geometry supports Stack by adding a green cube and Sort by adding a second arm. Low visual fidelity is sufficient for the basic benchmark. The physical arrangement, grasp dynamics, reset regions, and success criteria matter from the start.

## What the package supplies

| Asset | How it applies |
|---|---|
| [Single-arm SO-101 model](../guidance/track1_details/track1_reference_scripts/assets/SO101/) | URDF, SRDF, 14 STL meshes and 13 part files. The model includes the base, servos, arm links, five arm joints, moving gripper jaw, and fixed wrist-camera frame. Instantiate it twice for Sort. |
| [Robot and wrist-camera example](../guidance/track1_details/track1_reference_scripts/scripts/robot.py) | Loads the URDF into SAPIEN and mounts a camera on the robot. Its red demonstration object has different visual and collision dimensions. |
| [Front-camera scene](../guidance/track1_details/track1_reference_scripts/scripts/front_camera.py) | Builds a red cube with matching visual and collision box half-extents of `(0.015, 0.015, 0.015)` metres. Its center is 0.015 m above the surface at rest. The script also demonstrates black boundary strips and front-camera placement. |
| [Calibration](../guidance/track1_details/track1_reference_scripts/calibration/) and [example images](../guidance/track1_details/track1_reference_scripts/examples/) | Five checkerboard photos, four example joint-calibration JSONs, camera views, and distortion examples. The JSONs describe particular hardware and need verification for the arms used on site. |
| [Recorded Lift episode](../guidance/track1_robot_console/data/eai/lift/videos/) | One front video and one wrist video, each 191 frames at 30 fps and 640 × 480. Useful for comparing framing, scale, and appearance. |

The course allows other simulators. Its ManiSkill suggestion concerns an SO-100 pick-and-place reference requiring adaptation. The supplied robot and camera examples run directly against the SAPIEN API. The package supplies example scenes and an interface stub. The three task environments, controllers, reset distributions and success detectors still need implementation. [Reference package](../guidance/track1_details/track1_reference_scripts/README.md)

## Table and markings

Figure 2 of the [real-world handout](../guidance/track1_details/track1_realworld_details.pdf) gives approximate, manually measured dimensions. Read left and right from the diagram with the arm bases along the near edge.

- The working section is 60 cm wide and the tabletop is 60 cm deep. The diagram shows another 58.2 cm of table beyond the 1.8 cm divider.
- The black tape is 1.8 cm wide. The three adjacent zones have clear widths of 16.6, 15.6, and 16.6 cm from left to right, each with a clear depth of 16.4 cm. The near edge of the taped zone boundary is 15 cm from the near table edge.
- The front camera's optical center projects onto the table 31.6 cm from the left edge and 26 cm from the near edge. Its height is 40.7 cm. The SAPIEN example places it at `(0.260, 0.316, 0.407)` m in its own coordinate frame.
- For the low-fidelity scene, use Figure 2 for the finite strip lengths and arm placements. Flat visual strips over a continuous collision surface will let cubes slide across the tape. The front-camera example uses long box colliders to illustrate the markings.

## Block geometry

The supplied screenshot reproduces Figure 3 of the real-world handout. Its labels give **approximate outer dimensions**, in centimetres, with each piece oriented as pictured. The front faces show uppercase letters and the reverse faces show digits or mathematical symbols. Solid red and green materials suffice for the first benchmark scenes.

| Shape | Footprint (cm) | Height (cm) |
|---|---:|---:|
| Cube | 3 × 3 | 3 |
| Thin blue rectangular block, upright | 3 × 1.5 | 6 |
| Red rectangular block, upright | 3 × 3 | 6 |
| Orange cylinder | 3 diameter | 3 |
| Orange curved wedge | 3 × 3 | 3 |
| Wooden arch | 6 × 3 | 3 |
| Teal half-cylinder | 3.4 × 3 | 1.7 |
| Small yellow triangular prism | 4.1 × 3 | 2 |
| Large orange triangular prism | 6 × 3 | 2.8 |

All three benchmarks use the **3 cm cube**. The other shapes are references for a possible custom task. The image leaves the arch opening and the curved wedge's exact profile unspecified.

## Tasks and success detection

| Task | Initial scene | Successful episode |
|---|---|---|
| Lift | Right arm, one red cube in the right-hand zone | Grasp the cube and lift it at least 5 cm above the tabletop. |
| Stack | Right arm, red and green cubes in the right-hand zone | Place the red cube centrally on the green cube and maintain a stable stack. |
| Sort | Both arms, red and green cubes in the shared middle zone | Place both cubes inside their respective outer target zones and keep them stable. |

**Open question for Sort.** Figure 6's final scene shows green on the left and red on the right. Its legend assigns red to the left zone and green to the right. The announcement says “corresponding target areas.” Confirm the intended mapping before scoring Sort.

Document which point on the cube is used for Lift height, the centering tolerance for Stack, the containment test for Sort, and the stability interval. Those choices affect reported success rates. The handout provides the physical outcomes, while the implementation must make the predicates reproducible. [Task diagrams, Figures 4–6](../guidance/track1_details/track1_realworld_details.pdf)

## Cameras and control

- **Observations.** The deployable policy receives RGB frames (`uint8`, shape `(480, 640, 3)`), a task prompt, and joint state. Lift and Stack use `front` and `wrist` with `right_arm` state. Sort uses `front`, `left_wrist`, and `right_wrist` with both arm states. The console also exposes `arm` as an alias for the right arm. Use the actual console contract when the dummy Gym example differs. [Console interface](../guidance/track1_robot_console/README.md)
- **Camera models.** Each wrist camera has a 50° vertical field of view. The front-camera example renders at 117.12° horizontal and 73.63° vertical. The real front lens has substantial distortion. The handout gives its measured intrinsics and five distortion coefficients. Undistorting and cropping reduces the field of view. The reference scripts show how to distort a simulated image or undistort a real one. [Camera scripts](../guidance/track1_details/track1_reference_scripts/scripts/)
- **Actions.** The real robot accepts absolute joint-position targets. Per arm, the order is shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll (all degrees), then gripper opening (percent). Lift and Stack use six values. Sort uses twelve, left arm first. Simulation permits other internal controllers, including IK or motion planning for trajectory collection. [Control specification, §3.2](../guidance/track1_details/track1_realworld_details.pdf)
- **Policy timing.** The console constructs `DummyPolicyConfig` and `DummyPolicy`, supports an optional `reset()`, and accepts `get_action()` or `get_actions()`. It consumes one target or a sequence of targets, in order, before requesting a fresh prediction. The action horizon therefore affects how soon the policy can react to a slipping cube. The console uses a nominal 30 Hz control rate. [Policy adapter](../guidance/track1_robot_console/scripts/policy_adapter.py) · [Control loop](../guidance/track1_robot_console/scripts/lift_loop.py)

## Evaluation and evidence

Each task needs a Gym-style environment with repeatable seeded reset, a step function, and task-specific success detection. Record the coordinate frame, object and zone geometry, reset distribution, action interface, exact success predicate, maximum episode length, and evaluation seeds. Run multiple seeded episodes, report success rates per task, and retain representative successes and failures for the presentation and report.

The grading reference scores trajectory collection and deployable-policy evaluation separately. For each task, an environment earns 1 point, collection above 50% success earns 1, and a deployable policy above 50% in simulation earns 1 (20–50% earns 0.5). Simulated object poses can support collection and scoring. The evaluated policy receives only images, prompt, and proprioception. Real-robot evaluation adds up to 1 point per task for above 30% success (10–30% earns 0.5). The literature review and self-defined task/method account for 2 and 6 further points respectively, with up to 2 bonus points for approved custom-task deployment. [Project Announcement, §§4.2–4.4](../guidance/2024389004_GG_1794129563920154830d6ae-fc67-46f5-a484-f0b711bd359c%281%29.pdf)

The handout describes 250 LeRobot trajectories (50 Lift, 100 Stack, 100 Sort). The local package contains the two Lift videos listed above, without corresponding state or action tables. The [console simulation](../guidance/track1_robot_console/scripts/console_simulation.py) loops the recording while updating virtual joint positions. It can exercise the policy interface, but the cubes in the video cannot respond to commands. Physics-based episodes are needed to measure manipulation success. The console's submission file is empty and the [reference policy](../guidance/track1_details/track1_reference_scripts/scripts/dummy_eval.py) generates random targets.

The intended real evaluation host has an i9-13900H, 32 GB RAM, and an RTX 4070 with 8 GB VRAM. The handout allows about 30 minutes for the team's on-site test. The December 30, 2026 presentation requires a robot or simulation video. The January 6, 2027 final submission calls for reproducible results, code, configurations, checkpoints, assets, and run instructions.
