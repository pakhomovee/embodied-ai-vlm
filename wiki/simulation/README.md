# Simulation

For the single-arm bonus task, use the [Home Copy guide](../home-copy-simulator.md). It covers switching from the TA viewer, camera masking, command units, build files and validation.

[Choose a simulator and run it offline](../../README.md#choose-a-simulator) · [Home Lift and Stack](../home_simulator.md) · [TA station scans and articulated poses](walkthrough-reconstruction.md)

The [Phase 4b contact study](phase4b.md) retained the baseline material after the lower-friction variant recovered two Stack replays and lost three Sort replays. The [unified camera fit](unified.md) remains a diagnostic profile. See the [TA closed-loop evaluation](../calibration/ta_closed_loop.md) for policy results.

[Phase 4a cube reconstruction and frozen physics benchmark](phase4a.md)

[Phase 3b wrist calibration and remaining errors](wrist-lens.md)

[Phase 3a demo timing and camera alignment](demo-motion.md)

[Phase 2 camera timing, usage and verification](camera-timing.md)

[Full-frame top and wrist rendering results](sensor-render.md)

[Policy camera update](policy-cameras.md) · [Station geometry, measured camera views and remaining calibration work](station-audit.md) · [Interactive demo comparison](station-views.html)

See the [fingertip geometry and compliance study](ta-fingers.md) for the full replay comparison and the decision to retain the baseline.

See the [experimental wrist and contact replay](ta-contact.md) for the latest comparison and remaining alignment errors.

## Calibrated TA simulator

```sh
uv run --locked python -m scripts.view_ta --task sort
```

The [free camera](interactive-review.md) opens a seeded Sort scene without a dataset. Try `--task lift` or `--task stack` to change the task. The [TA replay report](ta-refined.md) compares `ta_refined` with [`ta_fixed`](ta-fixed.md) across all 250 recordings and describes the remaining misses. The task scorers use simulated physics at 240 Hz.

## Scene assets

[Watch the synchronized top and wrist comparisons](camera-pairs.md) for the TA demonstrations and the separate reconstruction from home logs.

Use [the calibrated TA simulation](ta-calibration.md) with `setup=ta` for the paired follower joint units, gripper dynamics and separate wrist cameras. The page includes held-out demo comparisons and frozen MT-06 results.

The [overhead camera comparison](ta-front-comparison.md) pairs TA video frames with simulated arm poses. It tests a shared Lift and Stack camera fit and two distinct Sort views.

The [simulation and real-robot audit](sim-real-audit.md) compares both TA wrists, the full demonstration archive, MT-06 training and the saved home pickup. It includes joint-unit checks, camera registration, recorded command timing and a physics replay of the release.

Both galleries show the same 33 blocks, two camera modules or rigs, follower arm, front-camera observation and boundary tape. The shared portrait camera distance preserves the relative sizes of the nine measured shapes.

| Mode | Full gallery | Both sides of all 26 printed blocks | Rendering device on the project M4 |
|---|---|---|---|
| Fast, low-fidelity | [Raster gallery](figures/gallery.png) | [Letters and symbols](figures/symbol-collection.png) | Apple GPU via SAPIEN Vulkan and MoltenVK |
| Slower, high-fidelity | [Path-traced gallery](figures/gallery-raytraced.jpg) | [Letters and symbols](figures/collection-raytraced.png) | Apple GPU via Mitsuba Metal (original published sheet used LLVM) |

See [gallery commands and output locations](gallery.md) to reproduce either sheet, or [wood finishes](objects.md#natural-wood-finishes) for the three grain samples.

The first Lift and Stack policies train with the low-fidelity raster appearance. PPO collects live SAPIEN rigid-body rollouts through the finite-force joint drives. The appearance preset controls how the cameras render the scene. The scorer still uses geometry, contact, support and elapsed physics time. [Physics checks before PPO](../training/README.md#5-validate-contact-dynamics-before-rl) · [GPU server preflight](../training/runbook.md#1-prepare-the-gpu-server)

| Topic | Reference |
|---|---|
| Automatic CUDA, Metal and CPU selection | [Rendering devices and verification](gallery.md#which-device-renders-the-images) |
| Camera appearance and real-image comparisons | [Appearance profiles](appearance.md) |
| Fly around a task or play a TA demonstration | [Free camera and path-traced Lift review](interactive-review.md) |
| Ray-traced Lift pilot and comparison sheets | [First reconstruction](reconstruction.md) |
| Table, zones, mounts | [Station](station.md) |
| Intrinsics, boom, wrist board | [Cameras](cameras.md) |
| Block geometry and contact | [Objects](objects.md) |
| Physics clock and illumination | [Scene](physics.md) |
| Asset portraits and sheet layout | [Gallery](gallery.md) |
| Playable Lift, operator controls, recordings and the three-second hold preset | [Lift](tasks/lift.md) |
| Optional cap model, contact geometry and transfer experiment | [Shampoo-cap Lift](tasks/cap-lift.md) |
| Playable Stack, placement scoring and reference demonstration | [Stack](tasks/stack.md) |
| Playable Sort, dual-arm control and single-leader handoff | [Sort](tasks/sort.md) |
| Reset distributions, control loop, success checks and evaluation milestones | [Lift, Stack, and Sort implementation plan](tasks/implementation-plan.md) |

## Course assets

| Asset | How it applies |
|---|---|
| [Single-arm SO-101 model](../../guidance/track1_details/track1_reference_scripts/assets/SO101/) | URDF, SRDF, 14 STL meshes and 13 part files. The model includes the base, servos, arm links, five arm joints, moving gripper jaw, and fixed wrist-camera frame. Instantiate it twice for Sort. |
| [Robot and wrist-camera example](../../guidance/track1_details/track1_reference_scripts/scripts/robot.py) | Loads the URDF into SAPIEN and mounts a camera on the robot. Its red demonstration object has different visual and collision dimensions. |
| [Front-camera scene](../../guidance/track1_details/track1_reference_scripts/scripts/front_camera.py) | Builds a red cube with matching visual and collision box half-extents of `(0.015, 0.015, 0.015)` metres. Its center is 0.015 m above the surface at rest. The script also demonstrates black boundary strips and front-camera placement. |
| [Calibration](../../guidance/track1_details/track1_reference_scripts/calibration/) and [example images](../../guidance/track1_details/track1_reference_scripts/examples/) | Five checkerboard photos, four example joint-calibration JSONs, camera views, and distortion examples. The JSONs describe particular hardware and need verification for the arms used on site. |
| [Recorded Lift episode](../../guidance/track1_robot_console/data/eai/lift/videos/) | One front video and one wrist video, each 191 frames at 30 fps and 640 × 480. Useful for comparing framing, scale, and appearance. |

The course allows other simulators. Its ManiSkill suggestion concerns an SO-100 pick-and-place reference requiring adaptation. The supplied robot and camera examples run directly against the SAPIEN API. The package supplies example scenes and an interface stub. Lift, Stack and Sort implement seeded resets, synchronized observations, joint control, automatic scoring and demonstration recording. [Reference package](../../guidance/track1_details/track1_reference_scripts/README.md)
