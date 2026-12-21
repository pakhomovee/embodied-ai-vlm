# Home SO-101 checks and limits

This audit describes the code before centralization. The line numbers and imports below are historical. See the [settings guide](../../console/mt06_b/ARM_LIMITS.md) and [annotated settings](../../console/mt06_b/arm_limits.toml) for current behavior.

Audit of the working tree on 17 December 2026. Start with `./console/mt06_b/calibrate_arm.sh --auto --ta-torque` and the saved home_right position workflow. Sections below distinguish the physical scan, other launch modes, ordinary TA policy execution, and the separate local Lift tools. This is a snapshot of executable code, including local edits. Line references may drift. No motor settings were read or changed for this audit.

## Findings that affect this scan

- The scanner imports **SPEED = 400** and **LIMIT = 100** in raw register units. Earlier logs and some notes describe a previous speed of 50. Neither number is the trajectory speed in degrees per second. A register setting is distinct from measured speed or delivered torque.
- **--ta-torque** preserves the six existing RAM torque limits and still applies the local speed setting. The gripper maximum is a separate persistent register. No fixed 1000 runtime value follows from the flag.
- **Voltage and temperature are logged only** in the current scan. The software still checks servo status and torque state. The stricter health checks in the single-joint bench tool do not run just because its constants are imported.
- **The sustained stall branch cannot fire first.** Lag starts above 5, which immediately trips the excessive-error branch in the same iteration. Exactly 5 permits neither target advancement nor lag accumulation. The stage timer can still expire. Settling accepts error up to 4, larger than the 1.5° elbow probe. A stationary elbow can therefore pass the probe.
- **The timed stop, ordinary completion, faults and disconnect can leave torque on.** Release is a separate operation with readback. A command timer cannot guarantee physical standstill or thermal protection.

## 1. Physical scan and its dependencies

The TA console class is subclassed. The scanner supplies its own operation dispatcher, preflight, trajectory and feedback loop. It calls the base console's connection, feedback, camera, command, stop and release methods. It does not run the ordinary TA policy or the ordinary Reset trajectory.

| File and location | What actually happens |
|---|---|
| [console/mt06_b/calibrate_arm.sh L1](../../console/mt06_b/calibrate_arm.sh#L1) | Selects Python and the library path, disables OpenCL and launches the home module. Interpreter overrides can change the driver versions. |
| [console/mt06_b/home_arm.py L395](../../console/mt06_b/home_arm.py#L395) | Session selection, two saved references, original versus folded versus saved start, CLI exclusions, home port and scale. The fresh setup, manual recording, replay and fit also live here. |
| [scripts/home_motor_check.py L22](../../scripts/home_motor_check.py#L22) | Defines PORT, SPEED, LIMIT and require. The scan imports SPEED, LIMIT and require. The Move enum, pulse restrictions, preflight and feedback functions belong to the separate bench tool. |
| [console/mt06_b/home_scan.py L11](../../console/mt06_b/home_scan.py#L11) | Imports limits. Defines home side, task, camera roles, 4° wrist model threshold, original start, tolerances and views. |
| [console/mt06_b/home_scan.py L48](../../console/mt06_b/home_scan.py#L48) | bounds checks six finite values, workspace and at least 15 mm modeled jaw height under both angle conventions. |
| [scripts/lift_episode.py L18](../../scripts/lift_episode.py#L18) | The scan uses LO, HI and check_workspace. Pan −18…20°, lift −94…−27°, elbow 32…92°, flex 28…92°, roll −20…26°, jaw 17…46%. The modeled tip must satisfy 135 < x < 315, absolute y < 69 and −5 < z < 128 mm under two conventions. This file's separate tick controller is not used by Sweep. |
| [scripts/lift_reset_path.py L46](../../scripts/lift_reset_path.py#L46) | Uses the two jaw meshes, gripper limits and FK. clearance samples the largest joint change in increments no greater than 0.25, under nominal and corrected models. This is a table clearance approximation, not an obstacle or self-collision check. |
| [scripts/verify_follower_pose.py L20](../../scripts/verify_follower_pose.py#L20) | Kinematic chain from the URDF, joint transforms, gripper pose, projection and optical pose solver. These determine workspace, clearance and camera results. |
| [console/mt06_b/home_scan.py L102](../../console/mt06_b/home_scan.py#L102) | Saved and live wrist checks require 54 corners, RMS below 2 px, translation at most 10 mm and rotation at most 4°. |
| [console/mt06_b/home_scan.py L116](../../console/mt06_b/home_scan.py#L116) | Saved overhead image, frame dimensions, forward/backward optical flow, patch error below 15 and return error below 0.4 px. Requires 12 matches spanning at least two index intervals in both axes and P95 displacement at most 2 px. |
| [console/mt06_b/home_scan.py L155](../../console/mt06_b/home_scan.py#L155) | Verifies the saved registration and current configuration, both supported read-only captures, and 0.3 native-unit joint, 2 mm translation and 1° rotation repeatability. Uses reference 02 for the start. |
| [console/mt06_b/home_scan.py L201](../../console/mt06_b/home_scan.py#L201) | Saved start requires the broad registration window AND ±0.5° per joint and ±0.5 percentage point at the jaw from the saved reading. plan makes the 1.5° probe, pose sequence and return, holds jaw fixed, checks each waypoint and requires 18 mm modeled path clearance. |
| [console/mt06_b/home_scan.py L344](../../console/mt06_b/home_scan.py#L344) | Sweep.advance checks loop gaps up to 0.20 s, total time below 65 s, wrist frame age below 0.18 s and stage time below 10 s or 16 s during departure. Checks measured and proposed poses. |
| [console/mt06_b/home_scan.py L376](../../console/mt06_b/home_scan.py#L376) | Tracking error compares encoder readings with the last commanded goal. See the 5, 0.35 s and 4 interactions above. The raw maximum includes jaw percentage points as well as degrees. |
| [console/mt06_b/home_scan.py L404](../../console/mt06_b/home_scan.py#L404) | Current active speed is 10°/s, including departure. The older 1, 2 and 3.5 branches are comments. Interpolation scales the joint vector by the minimum of remaining distance, 10 and elapsed time × 10. The 0.20 s timing bound makes the effective per-cycle ceiling at most 2° for moving arm axes. |
| [console/mt06_b/home_scan.py L419](../../console/mt06_b/home_scan.py#L419) | A change above 0.22 resets the stability anchor. Requires 0.55 s settled and a wrist image received at least 0.32 s after settling began. Captures measured positions. |
| [console/mt06_b/home_scan.py L434](../../console/mt06_b/home_scan.py#L434) | Camera worker startup, freshness and capture. process excludes images that cannot produce reliable wrist matches. |
| [console/mt06_b/home_scan.py L483](../../console/mt06_b/home_scan.py#L483) | Controller identity and register reads. health requires expected torque state and zero servo status. Voltage and temperature get a scan_health log entry only. verify_hold rechecks drive limits and readbacks after Reset. |
| [console/mt06_b/home_scan.py L613](../../console/mt06_b/home_scan.py#L613) | Preflight checks calibration identity, torque, live camera timing, plan, optical measurements and at most 3 mm change of translation residual against the saved reference. Reads joints again and rejects drift above 0.18. |
| [console/mt06_b/home_scan.py L675](../../console/mt06_b/home_scan.py#L675) | TA-mode limits require 0 < runtime ≤ maximum ≤ 1000, gripper maximum exactly 1000 and unchanged runtime values at engagement. |
| [console/mt06_b/home_scan.py L693](../../console/mt06_b/home_scan.py#L693) | Optional deadline, transient register writes and readback. Rejects nonzero velocity settings lower than requested. Local torque mode rejects a lower existing cap. Requires zero Goal_Time, start shift ≤0.18 and initial goal readback error <0.15 before enabling drives. |
| [console/mt06_b/home_scan.py L742](../../console/mt06_b/home_scan.py#L742) | Per-joint enable through the stop gate. During 0.6 s startup checks feedback drift <0.35 and loop gap <0.2 s. |
| [console/mt06_b/home_scan.py L753](../../console/mt06_b/home_scan.py#L753) | Optional 5 s command budget includes engagement. Periodic 0.25 s checks cover torque state, status, velocity and torque limits. Each cycle reads feedback, checks cameras, advances the sweep and sends through the TA gate. Nominal rate 30 Hz. |
| [console/mt06_b/home_scan.py L809](../../console/mt06_b/home_scan.py#L809) | Task, units, arm identity, camera ports, read-only and Reset restrictions. Checks readiness again for Run, requires previous pose difference <0.2 and saved-position readiness age <60 s. Release verifies torque off. Disconnect explicitly preserves torque. |
| [console/mt06_b/home_scan.py L938](../../console/mt06_b/home_scan.py#L938) | GUI readiness, button availability, pose and limit display, confirmation dialogs and stop handling. |
| [console/mt06_b/home_scan.py L1087](../../console/mt06_b/home_scan.py#L1087) | Launch, session settings, completion and release verification. Full scans need the final unobstructed front check and optical report. Timed diagnostics skip the fit. Simulation checks ideal feedback, visibility and return separately. |
| [scripts/mt01_home_ta.py L194](../../scripts/mt01_home_ta.py#L194) | Selects the bundled console, serial identity and session logger. MacController.base_offset checks the connected calibration against installed-home-right.json. The scan does not inherit the Mac policy dispatcher. |
| [scripts/check_home_lift.py L105](../../scripts/check_home_lift.py#L105) | Checks the home angle file digest, joint order and consistency of tick-to-angle offsets. |
| [scripts/mt01_wrist_projection.py L11](../../scripts/mt01_wrist_projection.py#L11) | Checks the optical fit and assumed joint offsets before building the home camera model. |

### Other start modes in the same file

- [console/mt06_b/home_scan.py L58](../../console/mt06_b/home_scan.py#L58) — conventional Reset checks joint ranges, jaw 18–26%, workspace, interpolated path, clearance and subsequent scan eligibility. Original start is [−4, −78, 78, 63, 0, 22] with tolerances [3, 2, 1.3, 2, 5, 4].
- [console/mt06_b/home_scan.py L262](../../console/mt06_b/home_scan.py#L262) — folded recognition, calibration agreement, elbow-first rise, tick margins, restrictions on nonmoving axes, clearance and shoulder bridge. These special checks apply only during the folded approach.
- [console/mt06_b/home_scan.py L539](../../console/mt06_b/home_scan.py#L539) — read-only rest sampling, stability, camera acquisition, board visibility and Reset eligibility. A rest check does not authorize the scan. Also see rest_session at line 1056.

## 2. Positioning, cameras and calibration acceptance

| File | Checks and inputs |
|---|---|
| [console/mt06_b/position.py L12](../../console/mt06_b/position.py#L12) | Registration range [−16…−6, −56…−48, 36…46, 87…91, 0…18, 18…26]. Checks all five follower profiles, observed home roll travel, console and URDF ranges, correction hypotheses and workspace corners. The framing suggestion is optional. History requires one second within three ticks. |
| [console/mt06_b/position.py L122](../../console/mt06_b/position.py#L122) | Full grid, handedness, polarity, contrast, frame margins, expected image size, finite pose above the table and optical comparison with FK. |
| [console/mt06_b/position_ui.py L22](../../console/mt06_b/position_ui.py#L22) | Read-only serial verification, frame age under 0.15 s, camera skew ≤80 ms, saved board geometry, scale, shape, grid verification, RMS and encoder eligibility. The read-only assistant may label an occluded front view unverified. Powered preflight separately checks visible matches. |
| [console/mt06_b/position_ui.py L364](../../console/mt06_b/position_ui.py#L364) | 10 mm or 3° review flags. On save rechecks support, eligibility and drift ≤0.22. update at line 486 checks fresh verification within 1.5 s, camera/encoder skew ≤0.1 s and post-click readings. |
| [console/mt06_b/sheet_guide.py L1](../../console/mt06_b/sheet_guide.py#L1) | Live placement preview, stale-image comparison, target frame and direction hints. Calls the shared sheet solver. |
| [console/mt06_b/stationary.py L21](../../console/mt06_b/stationary.py#L21) | Home versus TA optics, frame size, lens and pose prior, projection, uncovered tape and covered sheet registration. |
| [console/mt06_b/calibrate.py L622](../../console/mt06_b/calibrate.py#L622) | Plane pose and held-out error, tape geometry, square registration, pitch, orientation, full or partial grid and wrist grid matching. See square_alignment at 710, fit_checker at 820 and match_wrist_grid at 865. Includes 7 mm square error, ±20 mm centering and 80–107 mm scale-bar acceptance. |
| [console/mt06_b/home_arm.py L41](../../console/mt06_b/home_arm.py#L41) | Camera model and lens dimensions, wrist match minimum of 10 corners for individual scan views. Solver checks geometry, numerical rank, conditioning and convergence. Standard report requires nine views and at least [5, 10, 10, 5]° span in the first four axes. |
| [console/mt06_b/home_arm.py L221](../../console/mt06_b/home_arm.py#L221) | Board verification and P95 shift check. Manual capture also checks joint stability, frame synchrony and view diversity. |
| [scripts/measure_follower.py L22](../../scripts/measure_follower.py#L22) | Manual and positioning reader checks model, ID, operating mode, torque off, offsets, stored limits, read errors and single-turn tick range. |
| [scripts/inspect_follower.py L20](../../scripts/inspect_follower.py#L20) | Model and register reads, signed decoding, range diagnostics and optional tracking telemetry. The optional report does not configure motors. |
| [scripts/follower_ranges.py L65](../../scripts/follower_ranges.py#L65) | Direction, midpoint, degree conversion and jaw clipping. Endpoint fitting earlier in this file belongs to calibration preparation. |
| [scripts/align_iphone.py L498](../../scripts/align_iphone.py#L498) | LocalVideo stream and frame handling. The scanner uses its own capture worker. |
| [scripts/calibrate_wrist.py L17](../../scripts/calibrate_wrist.py#L17) | USB device identity imported through check_home_lift. Lens calibration has separate pattern, image size and view-quality checks. |

## 3. Shared TA console and installed driver

The default Mac launcher resolved robot_console to the guidance directory below. An extracted copy in runs/ta-v2.* is reference material. The local scan bypasses the policy adapter when sending its own targets.

| Source | Scope |
|---|---|
| [guidance/track1_robot_console/scripts/robot_console.py L40](../../guidance/track1_robot_console/scripts/robot_console.py#L40) | TA constants, command gate at 139, camera workers at 190, port identity, calibration, position mode and zero read retries at 250, finite state and camera age at 296. Camera age limit 0.4 s and startup timeout 8 s. |
| [guidance/track1_robot_console/scripts/robot_console.py L376](../../guidance/track1_robot_console/scripts/robot_console.py#L376) | send and send_policy_target. The scan invokes these directly. The jaw value in the displayed sent vector is clipped to 0–100. The base Reset method at 404 and run_lift at 473 are separate. |
| [guidance/track1_robot_console/scripts/robot_console.py L495](../../guidance/track1_robot_console/scripts/robot_console.py#L495) | Release, operation logging and error handling. GUI readiness and command gating at 982, Stop, reset latch and close at 1042. Torque-on-disconnect behavior is set at follower creation. |
| [guidance/track1_robot_console/scripts/joint_units.py L7](../../guidance/track1_robot_console/scripts/joint_units.py#L7) | SINGLE_LIMITS_DEG, encoder spans and float32 conversions. Used in registration validation. Policy clamps depend on the execution mode. |
| [guidance/track1_robot_console/scripts/camera_monitor.py L1](../../guidance/track1_robot_console/scripts/camera_monitor.py#L1) | TA camera roles, default stream checks. The home scanner substitutes its capture callback. |
| [guidance/track1_robot_console/scripts/lift_loop.py L1](../../guidance/track1_robot_console/scripts/lift_loop.py#L1) | Joint order and normal TA policy loop timing. The scan has its own 30 Hz loop. |
| [guidance/track1_robot_console/scripts/policy_adapter.py L61](../../guidance/track1_robot_console/scripts/policy_adapter.py#L61) | Normal TA policy shape, finiteness and bounds. Separate from the scan path. |
| [guidance/track1_robot_console/scripts/arm_port_finder.py L1](../../guidance/track1_robot_console/scripts/arm_port_finder.py#L1) | Separate port-discovery utility. The physical calibration launcher fixes the home_right port. |

### Driver code on this Mac

The following paths are relative to `scripts/h0/.venv/lib/python3.12/site-packages/`. These are installed dependencies and can vary with the interpreter. The hardware's internal protections and actual RAM values cannot be inferred solely from Python defaults.

| Installed file | Role |
|---|---|
| `lerobot/robots/robot.py` | Selects calibration directory, ID and file. |
| `lerobot/robots/so_follower/config_so_follower.py` | Degree mode, retry and disconnect defaults, gain settings and optional relative target cap. max_relative_target defaults to None. |
| `lerobot/robots/so_follower/so_follower.py` | Joint normalization modes, calibration check, read and send. configure writes gains and gripper settings during the normal policy configuration path. The scanner connects to the bus directly. |
| `lerobot/robots/utils.py` | Optional ensure_safe_goal_position clamp. The console does not request this optional cap in open_robots. |
| `lerobot/motors/motors_bus.py` | Calibration validation and normalization at 854–915, read/write and communication handling. Normalized ranges clip. Degree outputs use midpoint and resolution conversion without an equivalent angle clamp there. |
| `lerobot/motors/feetech/feetech.py` | Motor identification, calibration match, configuration, sign handling and torque enable/disable. |
| `lerobot/motors/feetech/tables.py` | Register definitions. Max_Torque_Limit at 16, gains at 21–23, dead zones at 26–27, torque enable 40, goal position 42, goal time 44, velocity 46, runtime torque 48, position 56, load 60, voltage 62, temperature 63 and status 65. |
| `lerobot/motors/encoding_utils.py` | Sign/magnitude representation and value checks. |
| `scservo_sdk/port_handler.py`, `packet_handler.py`, `protocol_packet_handler.py`, `group_sync_read.py`, `group_sync_write.py`, `scservo_def.py` under the same SDK directory | Serial timeouts, protocol selection, packet and response validity, group membership, write packing and communication status codes. These are transport checks, not trajectory settings. |

## 4. Configuration and geometry inputs

| File | Role |
|---|---|
| [output/mt01-wrist/manual-check/post-calibration-readback.json](../../output/mt01-wrist/manual-check/post-calibration-readback.json) | Stored register snapshot for home limits and manual reader verification. |
| [output/mt01-wrist/manual-check/installed-home-right.json](../../output/mt01-wrist/manual-check/installed-home-right.json) | Reviewed calibration compared with the connected follower. LeRobot also loads the runtime profile at `~/.cache/huggingface/lerobot/calibration/robots/so_follower/home_right.json` on this machine. |
| [configs/mt01_home_angles.json](../../configs/mt01_home_angles.json) and [configs/mt01_home_wrist.json](../../configs/mt01_home_wrist.json) | Manual offsets, alignment assumptions and mount. |
| [output/mt01-wrist/wrist.json](../../output/mt01-wrist/wrist.json) and [console/mt06_b/home_front.json](../../console/mt06_b/home_front.json) | Wrist intrinsics and home front-camera prior. |
| [guidance/track1_details/track1_reference_scripts/assets/SO101/so101.urdf L351](../../guidance/track1_details/track1_reference_scripts/assets/SO101/so101.urdf#L351) | Joint ranges and transforms. The scan reads the geometric limits, not the URDF velocity or effort attributes for its servo commands. Jaw meshes are adjacent under `assets/Wrist_Cam_Mount_32x32_UVC_Module_SO101.stl` and `assets/moving_jaw_so101_v1.stl`. |
| [guidance/track1_details/track1_reference_scripts/calibration/robot_joints/eai-robot-bi-follower_right.json](../../guidance/track1_details/track1_reference_scripts/calibration/robot_joints/eai-robot-bi-follower_right.json) and [guidance/track1_details/track1_reference_scripts/calibration/robot_joints/eai-robot-bi-follower_left.json](../../guidance/track1_details/track1_reference_scripts/calibration/robot_joints/eai-robot-bi-follower_left.json) | Paired TA saved motor ranges for registration-window validation. |
| [guidance/track1_details/track1_reference_scripts/calibration/robot_joints/eai-robot-right-follower-arm.json](../../guidance/track1_details/track1_reference_scripts/calibration/robot_joints/eai-robot-right-follower-arm.json) and [guidance/track1_details/track1_reference_scripts/calibration/robot_joints/eai-robot-left-follower-arm.json](../../guidance/track1_details/track1_reference_scripts/calibration/robot_joints/eai-robot-left-follower-arm.json) | Standalone TA saved ranges for the same check. |

Local session inputs include `runs/home-position/selected.json` when present, the selected session's `settings.json`, the referenced board's `home_calibration.json` and `front.png`, and `reference-01` and `reference-02` measurement JSON and wrist images. The scan recomputes the comparison. The position session's limits.json and repeatability.json, scan plan.json, scan logs and reports are evidence rather than editable control inputs.

## 5. Separate workflows with similar checks

These are listed to distinguish same-named checks and shared constants from the active scan. Editing a shared import can affect multiple programs.

| File | Separate function |
|---|---|
| [scripts/home_motor_check.py L65](../../scripts/home_motor_check.py#L65) | Single-joint bench preflight, register checks, allowed motion, hold, feedback and deadlines. |
| [scripts/lift_episode.py L58](../../scripts/lift_episode.py#L58) | Local policy controller with MAX_LEAD 8 ticks, MAX_LAG 10 ticks, STALL_S 0.35 s, target checks, camera and elbow feedback. These do not replace Sweep.advance. |
| [scripts/try_home_lift.py L57](../../scripts/try_home_lift.py#L57) | Start tolerances, command bounds, raw writes, hold/reset, shutdown and deadlines. |
| [scripts/hold_home_pose.py L51](../../scripts/hold_home_pose.py#L51) | Calibration, distance from stops, hold preflight, capped drive settings, drift and post-release checks. |
| [scripts/lift_pause.py L14](../../scripts/lift_pause.py#L14) | Timed pause, confirmation, per-joint drive settings, tracking and stationary checks. |
| [scripts/bench_lift_tracking.py L25](../../scripts/bench_lift_tracking.py#L25) | Bench-specific rest, tracking plan, pause, attempt and release. |
| [scripts/test_live_lift.py L1](../../scripts/test_live_lift.py#L1) | Physical live-policy step/test runner with tracking, hold, elbow and release checks. |
| [scripts/reset_lift_shoulder.py L17](../../scripts/reset_lift_shoulder.py#L17) and [scripts/reset_lift_wrist.py L17](../../scripts/reset_lift_wrist.py#L17) | Dedicated joint Reset procedures with start, travel and feedback checks. |
| [scripts/lift_home.py L20](../../scripts/lift_home.py#L20) and [configs/lift_home_right.json](../../configs/lift_home_right.json) | Home, staged and supported positions, tolerances, stored limits, margins and reset validation. |
| [scripts/course_lift_reset.py L20](../../scripts/course_lift_reset.py#L20) and [scripts/lift_handoff.py L12](../../scripts/lift_handoff.py#L12) | Course Reset trajectory validation, calibrated target intervals and handoff comparisons. |
| [scripts/calibrate_home_limits.py L26](../../scripts/calibrate_home_limits.py#L26) | Separate installation and verification of measured persistent min/max positions. |
| [scripts/check_course_home.py L24](../../scripts/check_course_home.py#L24), [scripts/phone_reseat.py L1](../../scripts/phone_reseat.py#L1) and [scripts/live_lift_readonly.py L1](../../scripts/live_lift_readonly.py#L1) | Camera registration, stationary input and target checks for the other Lift tools. |
| [scripts/mt01_home_ta.py L207](../../scripts/mt01_home_ta.py#L207) | Mac policy start, waypoint, fitted offsets and task-specific controller dispatch. See also the separate MT-06 policy and grasp checks. |
| [scripts/mt01_course_policy.py L91](../../scripts/mt01_course_policy.py#L91), [scripts/mt01_action_chunks.py L71](../../scripts/mt01_action_chunks.py#L71) and [scripts/mt06_course_policy.py L83](../../scripts/mt06_course_policy.py#L83) | Model-specific target bounds and per-command slew from the loaded release. MT-06 inherits the single-arm policy. |
| [scripts/mt06_grasp_lift.py L19](../../scripts/mt06_grasp_lift.py#L19) | Grasp progress, path and ascent constraints, visual and hold checks. |
| [console/mt06_b/dummy_eval.py L132](../../console/mt06_b/dummy_eval.py#L132) | Portable policy adapter loads release bounds and slew. Lines 240–259 apply clipping, coordinate conversion and consistency checks. It is not the calibration controller. |
| [configs/training.yaml L1](../../configs/training.yaml#L1), [src/so101/actuator/targets.py L15](../../src/so101/actuator/targets.py#L15) and [src/so101/policy/chunks.py L25](../../src/so101/policy/chunks.py#L25) | Training/default label ranges, slew and normalized targets. Deployed models may use their own packaged config.json. |
| [src/so101/actuator/joints.py L15](../../src/so101/actuator/joints.py#L15), [src/so101/actuator/ta.py L1](../../src/so101/actuator/ta.py#L1), [src/so101/actuator/teleop.py L1](../../src/so101/actuator/teleop.py#L1) and [src/so101/actuator/leader.py L1](../../src/so101/actuator/leader.py#L1) | Simulator command ranges and clipping, unit conversions, teleoperation and leader read checks. |
| [configs/actuation/follower.yaml](../../configs/actuation/follower.yaml), [configs/setup/ta.yaml](../../configs/setup/ta.yaml), [configs/single_arm_env.yaml](../../configs/single_arm_env.yaml) and [src/so101/simulator/station.py](../../src/so101/simulator/station.py) | Simulated drive and force settings. |
| [guidance/track1_robot_console/scripts/console_simulation.py](../../guidance/track1_robot_console/scripts/console_simulation.py), [scripts/ta_sim_physics.py](../../scripts/ta_sim_physics.py), [scripts/auto_lift_sim.py](../../scripts/auto_lift_sim.py) and [scripts/audit_home_tracking.py](../../scripts/audit_home_tracking.py) | Simulation and offline tracking comparisons. |
| [scripts/check_lift_elbow.py](../../scripts/check_lift_elbow.py), [scripts/replay_lift_control.py](../../scripts/replay_lift_control.py) and [scripts/replay_course_lift.py](../../scripts/replay_course_lift.py) | Historical log and command replay. These do not set live registers. |

## 6. Verification

Offline tests only. Ran [tests/test_home_scan_console.py](../../tests/test_home_scan_console.py), [tests/test_position_assistant.py](../../tests/test_position_assistant.py), [tests/test_sheet_guide.py](../../tests/test_sheet_guide.py), [tests/test_inspect_follower.py](../../tests/test_inspect_follower.py) and [tests/test_home_arm_optical.py](../../tests/test_home_arm_optical.py). Of 36 tests, 29 passed and 7 failed in the scan console suite.

| Test | Observed difference |
|---|---|
| test_controller, test_direct_position_scan, test_reset_check_scan | Simulated maximum command increment 0.3333 versus the tests' 0.171 ceiling. |
| test_feedback_stops, test_timed_scan_stall_first | The fixed simulated encoder did not produce the expected stall exception. |
| test_short_lag_recovers_without_advancing_while_behind | The simulated command advanced while the test expected a hold. |
| test_health_logs_offending_readings | Simulated low voltage and high temperature were logged without the expected exception. |

Other relevant test files include [tests/test_home_motor.py](../../tests/test_home_motor.py), [tests/test_home_limits.py](../../tests/test_home_limits.py), [tests/test_home_readback.py](../../tests/test_home_readback.py), [tests/test_hold_home_pose.py](../../tests/test_hold_home_pose.py), [tests/test_bench_lift_tracking.py](../../tests/test_bench_lift_tracking.py), [tests/test_lift_home.py](../../tests/test_lift_home.py), [tests/test_lift_pause.py](../../tests/test_lift_pause.py), [tests/test_try_home_lift.py](../../tests/test_try_home_lift.py), [tests/test_course_lift_reset.py](../../tests/test_course_lift_reset.py), [tests/test_reset_lift_shoulder.py](../../tests/test_reset_lift_shoulder.py), [tests/test_reset_lift_wrist.py](../../tests/test_reset_lift_wrist.py), [tests/test_live_policy_step.py](../../tests/test_live_policy_step.py), [tests/test_mt01_home_ta.py](../../tests/test_mt01_home_ta.py), [tests/test_mt06_grasp_lift.py](../../tests/test_mt06_grasp_lift.py), [tests/test_mt06_b_adapter.py](../../tests/test_mt06_b_adapter.py), [tests/test_stationary.py](../../tests/test_stationary.py) and [tests/test_ta_checkerboard.py](../../tests/test_ta_checkerboard.py). Tests describe expectations and do not impose live limits.
