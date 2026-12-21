# SO-101 calibration guide

Calibration answers three different questions. What does an encoder reading mean? Where are the arm, cameras and cubes relative to one another? How closely does the simulator reproduce what the cameras and motors recorded? Keep the answers separate when moving a policy between the home follower, the TA console and simulation.

| What we calibrate | Evidence | Where the result belongs |
|---|---|---|
| Motor IDs, direction, homing offsets and travel limits | Saved follower profiles and register readback | LeRobot, separately for each physical arm |
| Joint units and jaw percentage | Encoder samples and the demonstration state grid | Archive reader or console interface |
| Joint zeros and base placement | Home photographs, TA cube silhouettes and jaw closures | Setup-specific geometry or an explicitly selected policy correction |
| Camera lens, pose and appearance | Checkerboards, tape crossings, fingertips and cube outlines | Image projection, preprocessing and rendering |
| Table, object placement and reset | Measured landmarks, first frames and recorded joint states | Scene construction and evaluation |
| Jaw travel, actuator response and contact | Recorded requests, measured movement and replay outcomes | Simulator drives, collision geometry and task-specific fits |

## 1. Motor profiles and units

The home setup has one right follower. Lift and Stack use the right arm. Sort uses left then right. Each arm has six channels in the order below. The [TA calibration directory](../guidance/track1_details/track1_reference_scripts/calibration/robot_joints) contains both paired and standalone examples. The paired files reproduce the archive's state spacing. The standalone left profile differs. Use the profile belonging to the actual follower for a live connection.

| ID | Joint | Home right ticks | TA paired right ticks | TA paired left ticks |
|---:|---|---:|---:|---:|
| 1 | Shoulder pan | 803–3500 | 724–3312 | 688–3261 |
| 2 | Shoulder lift | 875–3257 | 825–3217 | 818–3200 |
| 3 | Elbow flex | 772–2969 | 870–3108 | 853–3055 |
| 4 | Wrist flex | 872–3206 | 855–3249 | 889–3269 |
| 5 | Wrist roll | 0–4095 | 155–3988 | 112–3979 |
| 6 | Gripper | 2057–3400 | 1581–3410 | 1613–3386 |

**Home measurement.** Two guided recordings yielded 12,554 samples. Five stored intervals match the observed extremes. Wrist roll covered only 1002–2572 ticks. Its retained 0–4095 range supplies a midpoint, with mechanical travel still uncertain. The existing signed homing offsets were preserved. Position feedback already includes them. Adding the offsets again would shift the readings.

**TA archive.** Reconstructing ticks from the paired spans and encoding them again reproduced all float32 state values across 67,343 rows in 250 demonstrations. This verifies the scale. It cannot determine the physical link angle at zero. Recorded actions have a different quantization grid.

For tick position `t`, stored minimum `L`, maximum `H`, span `S = H − L` and midpoint `M = (L + H) / 2`, keep fractional midpoints.

| Channel | Conversion |
|---|---|
| Five joint angles in degrees | `(t − M) × 360 / 4095` |
| Five normalized positions | `n = 200 × (t − L) / S − 100` |
| Normalized position to degrees | `n × S × 360 / (200 × 4095)` |
| Jaw opening in percent | `100 × (t − L) / S` |

The supplied **TA console v2** defaults to normalized feedback and targets for the first five channels. Degree mode remains available. The gripper always uses percent travel. The frozen MT-01 and MT-06 releases expect degrees. Convert only at a boundary where units change. For example, a normalized right TA wrist roll of 7.98 corresponds to about 13.44°. The same number supplied directly in degree mode commands 7.98°.

## 2. Joint origins and base placement

A servo can reach its target tick while the modeled fingertips miss the cube. Encoder ranges define the coordinate scale and midpoint. The physical angle of each link, the arm's mount and the table frame determine where the fingers land.

**Home right.** Side photographs synchronized with encoder readings and a wrist board fit gave offsets of `[+6.34, −4.30, −5.10, −0.80, 0]` degrees. A later table alignment added 2° to pan. The historical corrected home runner therefore used `[+8.34, −4.30, −5.10, −0.80, 0]`. This estimate belongs to that home setup.

**TA arms.** The offline analysis matched first-frame cube positions, pre-grasp wrist silhouettes, finger landmarks and jaw closure poses. It fitted the base translations, joint offsets and wrist optics together. The three policy hypotheses below use additive degrees. Jaw offset is zero throughout.

| Arm | Hypothesis | Pan | Shoulder lift | Elbow flex | Wrist flex | Wrist roll |
|---|---|---:|---:|---:|---:|---:|
| Both | A · No correction | 0 | 0 | 0 | 0 | 0 |
| Right | B · Fixed lens center | −1.51 | +1.93 | −10.91 | −2.37 | +0.58 |
| Right | C · Movable lens center | −2.13 | +0.25 | −7.89 | −5.00 | +3.89 |
| Left | B · Fixed lens center | −2.93 | −0.80 | −5.56 | +0.23 | −0.12 |
| Left | C · Movable lens center | −3.06 | −0.73 | −5.34 | −2.21 | +4.47 |

B holds the wrist lens center fixed relative to the gripper during fitting. C estimates that center too. Both mounts stay rigid during a rollout. The [B geometry](../configs/setup/ta_fixed.yaml) shifts the simulated right base by (−12.03, −1.25, −0.43) mm and the left by (−2.62, −7.95, −0.51) mm in world coordinates. These translations are scene parameters. Never add them to joint targets.

**How reliable is the elbow estimate?** In 500 episode resamples per arm and camera assumption, the middle 95% of right elbow estimates spanned −12.00° to −9.69° for B and −9.57° to −6.59° for C. Fifty B fits reached the −12° search bound. Both models gave about 7 mm median horizontal pinch error on reserved closures. Independent right-arm fits gave −5.44° on Lift, −7.57° on Stack and −9.20° on Sort. Shoulder lift and wrist flex can compensate for elbow changes. This supports a negative adjustment in the model but leaves the physical zero uncertain.

### Applying an experimental policy correction

For each arm, append a zero to the selected five-angle vector to form `d`. Work in degrees and jaw percent. Apply the inverse to every absolute target in the plan.

```python
policy_state = measured_follower_state + d
follower_target = decoded_policy_target - d
previous_policy_target = applied_follower_target + d
```

The previous applied target sets the reference for the next command's slew limit. In normalized mode, convert the five feedback channels to degrees before adding `d` and convert the five target channels back after subtracting it. The [simulator drive](../src/so101/actuator/joints.py) separately maps follower angles to model angles and back. Keep the simulator geometry and the policy hypothesis independently selectable.

## 3. Cameras, table and objects

The [unified station workflow](calibration/station.md) reuses both Sort fits for all three TA tasks. The home station needs only the right arm. The independent front-camera roll experiment remains diagnostic.

For a station check follow the [paper calibration guide](../console/mt06_b/CALIBRATION.md) and print the [A4 marker sheet](../console/mt06_b/target.pdf). The [calibration policy](../console/mt06_b/calibrate.py) uses the tape for the front view and a measured ArUco grid at nine poses per wrist. The [MT-06 adapter](../console/mt06_b/dummy_eval.py) accepts the exported camera profile through `SO101_ALIGNMENT`. It aligns the selected views at the cube mid-height plane before resizing. Wrist fits replace hypothesis B for the first four joint corrections on both observations and commands. Sort requires a fit for each arm. Roll retains B. Front-only alignment leaves all joint offsets unchanged. The closed-loop results below predate this optional alignment.

**Lens calibration** estimates focal lengths, principal point and distortion. **Pose calibration** locates the camera relative to the table or gripper. Use the resolution, orientation and crop of the calibration images. A low checkerboard error alone cannot validate a camera mount.

| Camera | Native image | What we measured or supplied |
|---|---|---|
| Home iPhone front | 1280 × 720 | 17 checkerboard views, focal lengths 991.73 and 981.97 px, one radial coefficient, held-out corner RMS 0.489 px |
| Home right wrist | 640 × 480 | 17 checkerboard views, focal lengths 461.43 and 463.51 px, two radial coefficients, five-fold corner RMS 0.322 px |
| TA front, looking down | 640 × 480 | Course focal lengths 570.22 and 570.18 px, principal point (327.46, 260.84) px and five distortion coefficients |
| TA wrists | 640 × 480 | Course example uses a 50° vertical field of view. B fitted effective focal lengths of about 1,206 px right and 1,139 px left at an assumed lens center. |

**Home scene.** Register the phone against the table edges, tape rails and crossbars. Check the base footprint separately. The observed tape opening was about 168 × 162 mm. The home wrist view shows the fixed finger on the left. The wrist-to-gripper transform remains an estimate. Moving the phone or remounting the wrist camera calls for a new pose check even if the lens is unchanged.

**TA references.** The [course package](../guidance/track1_details/track1_reference_scripts/README.md) provides five checkerboard images, [lens parameters](../guidance/track1_details/track1_reference_scripts/scripts/undistort.py), distortion examples, the robot model and an [example wrist mount](../guidance/track1_details/track1_reference_scripts/scripts/robot.py). The [original scene](../configs/setup/track1.yaml) records the table dimensions and lens parameters.

**What the videos added.** Four tape crossings were readable in 249 of 250 reset frames. With the course lens model held fixed, the fitted overhead pose reduced Lift intersection error from 34.7 to 2.2 px. The same pose gave 2.1 px on Stack. Sort framing shifted by about 27 px between episodes 48 and 49, so we fitted separate views. Cube centers were projected at 15 mm above the table for a 30 mm cube, with silhouette checks for placement and yaw. A cube can move before the gripper closes.

The first wrist fit aligned nearby finger corners. Distant cube silhouettes then exposed a projection error. The later fit used multiple depths, jaw readings and a timing term to constrain mount position, aim and focal length. The resulting effective focal lengths depend on the assumed camera center. Rendering also accounts for color response and depth-dependent focus. Lighting and blur affect policy images but do not change encoder units.

## 4. Gripper, motion and reset

| Quantity | Calibration and limits |
|---|---|
| Jaw travel | Map jaw percentage to the modeled hinge angle separately per arm. The [TA profile](../configs/setup/ta.yaml) gives effective lower stops near 18.40% right and 14.27% left. An applied opening can differ from a requested one. Equal percentages do not establish equal jaw gaps or grip force. |
| Jaw response | Compare opening and closing requests with the next 30 Hz reading. The shared fitted damping was 0.42 at stiffness 3 and force limit 0.35. This effective response includes recording lag. |
| Arm tracking | Compare measured and simulated motion under load. The [Stack fit](../configs/ta_session/ta_refined_stack.yaml) adjusts stiffness, damping, base placement and the lower jaw stop. The [Sort fit](../configs/ta_session/ta_refined_sort.yaml) adjusts the two arms separately. |
| Contact and objects | Check finger collision shapes, empty closure, closure around a 30 mm cube, fingertip clearance, support and release. A close request alone does not demonstrate a grasp. |
| Timing | Pair images with measured states, account for frame delay when fitting and distinguish 30 Hz control from 240 Hz physics. The policy predicts five executed commands per plan and updates jaw feedback each tick. |

**Reset is a separate choice.** The inspected v2 console performs reset in degrees even when the policy uses normalized units. Its Lift constants match the rounded normalized first-frame means. The degree equivalents below come from converting the recorded states before averaging. A reset target and a pose measured after settling can differ.

| Lift right | Pan | Shoulder lift | Elbow flex | Wrist flex | Wrist roll | Jaw % |
|---|---:|---:|---:|---:|---:|---:|
| Console reset | 8.16 | −89.46 | 88.48 | 71.62 | 7.98 | 22.41 |
| Recorded mean in degrees | 9.29 | −94.06 | 87.04 | 75.37 | 13.44 | 22.41 |

## 5. What the tests establish

The [geometry replay study](simulation/ta-fixed.md) and [session refinements](simulation/ta-refined.md) drive the simulator with recorded trajectories. The separate closed-loop study lets the frozen policies act on simulated observations. It used the simulator profiles available at revision `4e98215` plus the movable-center fit. Later experiments with overhead edge distortion, wrist focus, lighting and left jaw damping are outside these results.

| MT-06 round 20 | A | B | C |
|---|---:|---:|---:|
| Lift | 7/15 | 14/15 | 10/15 |
| Stack | 10/20 | 18/20 | 13/20 |
| Sort, partial | 11/14 | 13/13 | 12/13 |

Counts pool TA geometries with five repeated scene seeds per complete condition. Sort stopped early. The original course control is excluded. MT-01 round 10 had no successes on the tested TA variants but succeeded on the original course geometry. The strongest candidate for further MT-06 testing is **B as a complete vector**. The study does not verify physical joint zeros or predict a hardware success rate.
