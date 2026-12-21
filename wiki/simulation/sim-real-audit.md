# How well does the SO-101 simulation match the physical robots?

16 December 2026 · [Simulation index](README.md) · [Local interactive evidence](../../runs/console-v2/sim-real-audit/evidence.html) · [Measurements](../../experiments/records/sim-real-audit.json) · [Home physics replays](../../experiments/records/sim-real-tracking.json)

**The simulated arm reproduces much of the approach. Its grasp feedback and camera views diverge enough that a simulated pickup is weak evidence for a physical hold.** The most consequential discrepancy in the TA data is a joint-unit mismatch. At home the strongest discrepancy is the jaw reading during the reported pickup. A single camera correction cannot account for either.

This review covers existing recordings, saved calibration and logs only. No robot, camera, controller or trained weights were changed. Evidence labels distinguish **measured** values, **derived** calculations that depend on a model, and **unresolved** physical causes.

## Where to start

| Priority | Finding | Why it matters | First experiment |
|---|---|---|---|
| 1 | TA positions use normalized joint ranges. The simulation initializes joint angles using those raw numbers as degrees. | A frame can be paired with the wrong simulated pose even when all joint names match. | Convert the saved follower states using their exact spans. Compare projections at held-out poses before changing any reset. |
| 1 | The hardware and simulation disagree on gripper feedback near pickup. | The network receives a different indication of what is between the fingers. | Compare measured travel, visible finger separation and contact across empty and loaded trajectories for each arm. |
| 1 | The two real wrist views differ from each other and from the MT-06 nominal view. | The relative position of a cube and the fingers changes across cameras and depths. | Fit separate optical models from fixed and moving finger features. Test on independent episodes and openings. |
| 2 | Sort has two distinct front-view alignments. The home remap is depth dependent. | A fixed correction can help one task and worsen another. | Evaluate by setup group and height, keeping the raw image for comparison. |
| 2 | Home Lift executes a five-command plan in about 232 ms versus 167 ms in training. | Feedback arrives at different points in the motion. | Compare recorded sensor and send clocks with 30 Hz using the same poses, seeds and decoder. |
| 2 | Stack centrality and Sort bimanual carry are diagnostic only in the inspected training scorer. | A success count can hide behavior that differs from the requested procedure. | Report the diagnostic criteria alongside the published metrics and review borderline examples. |

## Evidence and comparisons

| Source | Lift | Stack | Sort | What it establishes |
|---|---:|---:|---:|---|
| [TA demonstration archive](../../dataset/lerobot-v3/real) | 50 episodes, 8,934 rows | 100, 24,883 | 100, 33,526 | Real operator data with a front stream plus one right wrist on single-arm tasks or both wrists on Sort |
| [Original simulation archive](../../dataset/lerobot-v3/sim) | 55, 18,506 | 57, 36,777 | 1, 346 | Historical recordings including failures. Sort is one scripted example. These are separate from MT-06's training rollouts. |
| [MT-06 release](https://huggingface.co/StanleyYang/so101-multitask-dagger-mt06-ensemble/tree/42c43b2590d47436a0a11063f2b0e8bc3e0efc51) | 98/100 | 91/100 | 90/100 | Published round-20 simulation validation counts. No physical success rates can be inferred. |
| Home MT-06 logs [12:34](../../runs/console-v2/home-ta-bmu_ypdi.jsonl) and [12:36–12:39](../../runs/console-v2/home-ta-yr9rwbsg.jsonl) | 3 runs, 1,762 commands | 1 run, 290 commands | Unavailable | Right follower, shelf phone, USB wrist. A separate Stack configuration and no left arm. |
| [Home simulation](../../scripts/mt01_home_scene.py) and [replay](../../scripts/mt01_grasp_study.py) | Logged starts and estimated cube poses | Separate geometry support | Unavailable | Local counterfactuals. A synthesized camera frame is never labeled as a real home frame. |

I used the locally saved [training branch 888a77f7](https://github.com/pakhomovee/embodied-ai-vlm/tree/888a77f74f8f17d6348ad1500aa9b56198a8dc0f), release `42c43b25`, and the working checkout based on `9e27ed7` including local home-runner changes. The branch describes the available training implementation. The release identifies the profile and model. This does not certify the exact generating commit of every training sample. [Course task definitions, Figures 1–6 and sections 2–4](../../guidance/track1_details/track1_realworld_details.pdf)

All 67,343 TA and 55,629 archived simulation rows passed index, episode-boundary and associated video-length checks. The audit traversed 168,212 TA and 111,604 simulation video frames and measured every fifth frame starting from each episode's frame zero, 33,887 and 22,412 images respectively. Video metrics use 192 × 144 RGB-equivalent inputs. Geometry uses the original 640 × 480 grid. Episodes are zero-indexed. Data timestamps and matching frame indices establish dataset alignment, without proving simultaneous physical exposure.

**How to interpret the evidence.** Archived demo statistics describe a historical simulator. MT-06 also changes the camera mount, appearance and dynamics. Replaying a policy on synthetic images lets it make new decisions. Replaying logged targets in physics removes those new decisions. The [console's recording-only mode](../../guidance/track1_robot_console/scripts/console_simulation.py) plays recorded video and updates a virtual joint vector directly. It cannot test closed-loop contact, visibility or stability.

## 1. Joint units, calibration and reset

**Measured.** The recorded arm channels fit LeRobot's −100…100 normalization exactly. For each task, side and channel, I searched integer encoder spans from 1 to 4,095 on early episodes. Re-encoding every value including later episodes reproduced the float32 readings exactly. The independently recovered state spans match the supplied [paired follower JSON files](../../guidance/track1_details/track1_reference_scripts/calibration/robot_joints). All six drive-mode flags are zero on both paired followers.

| Source | Pan | Shoulder lift | Elbow | Wrist flex | Wrist roll | Jaw |
|---|---:|---:|---:|---:|---:|---:|
| TA right state, all three tasks | 2588 | 2392 | 2238 | 2394 | 3833 | 1829 |
| TA right action grid, all three tasks | 2573 | 2400 | 2197 | 2588 | 3853 | 1577 |
| TA left state, Sort | 2573 | 2382 | 2202 | 2380 | 3867 | 1773 |
| TA left action grid, Sort | 2498 | 2385 | 2193 | 2329 | 3836 | 1317 |
| Standalone TA left example | 2506 | 2385 | 2074 | 2350 | 3834 | 1757 |
| Installed home right | 2697 | 2382 | 2197 | 2334 | 4095 | 1343 |

Numbers are ticks across the calibrated range. The standalone right and paired right spans coincide. The standalone left example would give the wrong joint scales for Sort. Neither a shared arm model nor a practice-console fixture supplies the correct ranges for all recordings. The recorded action grids differ from the follower readings. They are consistent with a separate command source. They do not prove which target reached the motor.

**Derived.** For the five arm axes use `degrees = normalized × span × 360 / (200 × 4095)`. The gripper remains in percent. The right factors are 1.13758, 1.05143, 0.98374, 1.05231 and 1.68484. The left factors are 1.13099, 1.04703, 0.96791, 1.04615 and 1.69978. These are calibration-midpoint angles. Absolute mechanical zero, horn indexing and mounting alignment still need their own evidence. [Conversion implementation](../../guidance/track1_robot_console/scripts/joint_units.py)

| Task and arm | Mean first frame as stored, also the rounded configured start | Same TA readings in follower degrees | Mean first frame of archived sim |
|---|---|---|---|
| Lift right | 8.16, −89.46, 88.48, 71.62, 7.98 | 9.29, −94.06, 87.04, 75.37, 13.44 | 8.72, −92.23, 85.21, 68.80, 7.87 |
| Stack right | 3.14, −93.87, 92.35, 71.37, 3.92 | 3.58, −98.70, 90.84, 75.11, 6.60 | 3.67, −97.81, 90.08, 68.47, 3.82 |
| Sort left | −4.34, −93.55, 91.68, 70.69, −2.18 | −4.91, −97.95, 88.73, 73.95, −3.70 | −4.34, −96.91, 89.24, 68.20, −2.12 |
| Sort right | 8.83, −87.42, 89.96, 70.31, 3.60 | 10.04, −91.92, 88.50, 73.98, 6.06 | 9.27, −90.62, 86.96, 67.35, 3.53 |

First-frame means reproduce the [console task table](../../guidance/track1_robot_console/scripts/robot_console.py) at its two-decimal precision. The [training station](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/simulator/station.py#L86-L105) interprets the configured starts as degrees before settling. Lift wrist roll alone differs by 5.46° before settling. The historical simulation starts repeat almost exactly. Converted TA Lift shoulder starts span −103.91° to −78.49° from the fifth to 95th percentile. A single reset cannot represent this variation. The current training profile varies joint gain and bias, so its starts are broader than the archive.

**Implications for real-data training.** The [old bounds audit](../../experiments/demonstrations.md#real-data-compatibility) counted numerical incompatibilities. Directly comparing raw TA actions to degree bounds mixes units. Under the explicit hypothesis that normalized commands use the receiving follower spans, MT-06 bound violations change from 67 to 1,155 Lift rows and from 953 to 5,556 Stack rows. For Sort the left count changes from 30 to 12,928 and the right from 440 to 3,595. Most converted exceptions involve shoulder lift. These are compatibility counts, not proof of unsafe or corrupt demonstrations. Preserve the source rows and the distinction between leader targets and follower readings when revisiting [projected BC labels](../data/real-bc.md).

**Home differs.** MT-06's [live adapter](../../scripts/mt06_course_policy.py) uses measured degrees. Applying the demonstration conversion to those readings again would distort them. The final home Lift correction adds [8.34°, −4.30°, −5.10°, −0.80°, 0°](../../configs/mt01_home_angles.json) including the [additional 2° pan correction](../../configs/mt01_home_wrist.json), and reverses the transformation on outgoing commands. The two measured side poses agreed on shoulder, elbow and wrist differences within about 0.23°. Wrist roll and jaw span were not independently established by those photos.

The [home start](../../scripts/mt01_home_ta.py) intentionally uses 67.30° wrist flex, about 1.5° below the settled reference. In the first two runs wrist flex read 67.95° and pan 8.21° or 9.00° in fitted coordinates. The third began at 11.73° pan, −98.01° shoulder, 86.90° elbow and 70.76° flex. Reset can finish inside a tolerance band. The simulation can directly set joint positions, zero velocities and settle without reproducing the physical approach to Reset. Folded-link interference remains a [modeled risk](../../experiments/mt01-sim-gap.md). No reset edit follows from this audit.

## 2. Compare the wrists separately

**Measured.** The TA Lift and Stack files each contain front and right-wrist images. Sort contains front, left wrist and right wrist aligned with the two six-channel arm vectors in left-then-right order. “Left mount” on the gripper describes where a board sits. “Left wrist” in the camera selector means the left robot. The [release](https://huggingface.co/StanleyYang/so101-multitask-dagger-mt06-ensemble/blob/42c43b2590d47436a0a11063f2b0e8bc3e0efc51/modeling_so101.py) uses the front and right camera embeddings for a single arm. The [home runner](../../scripts/mt01_home_ta.py) correctly assigns the right follower's USB camera to that role. Its single-arm setup cannot validate Sort.

In 6,747 paired Sort rows the left view had a green region covering over 5% of the image in 28.0% of samples. The right view had that much red in 69.9%. Both occurred in the same row 24.6% of the time and at least once in 95 of 100 episodes. The other color crossed 5% in 0% of left views and 1.1% of right views. In episode 42, frame 285 (9.50 s), both cubes are conspicuous in the wrists even though the foreground arms hide much of the scene in front. These are complementary views of different objects and motions. The two video streams share an episode, and each moves with its own follower. Their relative pose changes over time.

| Wrist view | Example landmark at 640 × 480 | Evidence and limits |
|---|---|---|
| TA reference camera link | Fixed finger near (417, 430) | Original right-side virtual mount. The fixed finger appears on the right in the archived Sort example. |
| MT-06 nominal | (113, 270) | Projected upper inner corner of fixed-finger mesh. Same local geometry for both arms before randomization. |
| TA right | Around (200, 410) | Lift 0 frame 68 and Sort 42 frame 109. Finger stays near the bottom left across checked episodes. |
| TA left | Around (205, 375) | Sort 42 frame 232 and Sort 99 frame 126. Left view is visibly softer. |
| Home USB | Near (255, 310) before projection | Earlier [home lens annotation](../../output/mt01-wrist/wrist.json). The exact tip feature and distortion convention differ slightly. |
| Projected home model | Around (120, 250) | Synthetic [descent view](../../runs/console-v2/mt06-review-MbrajiQo/projected-311.png) using the fitted pose. No synchronized home RGB for this run. |

Manual corners are approximate, especially on the blurry left view. The TA left and right example frames were selected separately near 40% jaw travel to expose the fixed fingers. The table compares stationary landmarks rather than identical world poses. A single landmark cannot recover a six-degree camera pose. The nominal right-to-TA discrepancy is roughly 50 pixels at 192 × 144 policy resolution.

**Why the views differ.** The [TA camera example](../../guidance/track1_details/track1_reference_scripts/scripts/robot.py) attaches a 50° vertical pinhole model to the URDF camera link. Its center in gripper coordinates is (0, −38.3, −68.0) mm, about 80 mm in front of the modeled board seat along the viewing direction. Treat that point as a virtual optical center. In the [MT-06 simulator](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/simulator/station.py#L29-L46), a half turn moves it to (0, +38.3, −68.0) mm. A further local rotation vector (0, 18, −13)° aims at the pinch area. The carrier visual is reflected because it shares a mesh with the fixed finger. Collision geometry retains its original orientation. The [home reconstruction](../../scripts/mt06_wrist.py) reproduces the intended transform. I found no extra software flip.

The [home USB fit](../../configs/mt01_home_wrist.json) gives (−1.7, +66.8, −8.1) mm, an effective 54.7° vertical field, 66.3 mm center separation and about 20.2° optical-axis disagreement with MT-06. These are effective calibrations, sensitive to assumed joint zeros. They do not measure where to move a camera. The [earlier virtual camera test](../../runs/console-v2/mt06-review-MbrajiQo/TA-camera-comparison.html) put one fixed mesh point within 20 pixels of the right-hand landmark in 88 of 50,000 randomized draws. That narrow landmark test is sensitive to the annotation, radius and occlusion. It does not estimate the percentage of useful training images.

### Sharpness, exposure and objects

The table shows median variance of the grayscale Laplacian after area resizing to 192 × 144. Larger values mean more high-frequency contrast. The open-jaw comparison restricts readings to 35–45%. Background, shadows, codec and cube coverage still affect the score.

| Task and wrist | TA, all | Archived sim, all | TA, open | Archived sim, open |
|---|---:|---:|---:|---:|
| Lift right | 36.8 | 244.8 | 33.5 | 274.2 |
| Stack right | 29.9 | 302.0 | 41.6 | 263.2 |
| Sort left | 8.6 | 108.8 | 12.5 | 217.0 |
| Sort right | 18.8 | 342.1 | 23.3 | 95.9 |

The TA front images were much closer in this measure, about 1,550–1,578 versus 1,678–1,776 in the archive. Bright clipping, the boom shadow, dark tape, cable occlusion, lens softness and moving highlights are visible in real footage. The TA Stack wrist's median proportion above grayscale 245 is 9.7%, versus zero in archived Stack. The archived sim uses different encoding and illumination. MT-06 adds randomized exposure, white balance, blur, noise, JPEG, lighting and surface variations. Sampling blur after resizing does not model distance-dependent focus, rolling exposure, auto-exposure history or exposure-time motion blur. These statistics describe the archive, not the distribution after all training augmentations.

TA cubes show printed letters or numbers and blank sides. Training samples the resting face, yaw, pigment, wood finish and markings. Home replay uses a plain red 29 mm box at an assumed orientation. The nominal training cube is 30 mm. At a fixed density of 1,000 kg/m³ those boxes weigh 24.4 g and 27.0 g in physics. Actual mass, edge rounding, friction, pad compression and wear are unknown. The [sampling code](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/simulator/cube_env.py) keeps simulated footprints inside the zone at spawn. Stack and Sort use 5 mm pair clearance at reset. Some real cubes visibly approach tape or each other. Perspective and the cube top can mimic overlap, so a footprint violation needs a calibrated base-plane measurement.

**Correction to the single-clip comparison.** TA Lift 0 showed about 15% red during its observed pickup. Across 50 Lift episodes the last sampled wrist frame has 20.9% median red coverage and a 13.5–30.1% central 90% range. The earlier paired home simulation showed about 48% from the training viewpoint and 30% through home projection at first lift. That earlier native-resolution measure used the largest red component. The archive scan counts all red pixels after resizing. Differences in phase, yaw, crop, print and color threshold prevent turning the ratio into a focal-length correction.

## 3. Front camera, table and depth

The [nominal station](../../configs/setup/track1.yaml) places the front lens 407 mm up, 260 mm from the near edge and 316 mm from the left edge. The home shelf fit puts the phone lens 655 mm up, (330, 218) mm in the home table frame. The nominal right-arm view is centered around (260, 165) mm in the analogous frame. The home square is 166 × 164 mm centered at (250, 2) mm, with 20 mm tape. The TA model uses 18 mm tape and three zones, outer openings 166 × 164 mm and middle opening 156 × 164 mm. At home the other zones, second follower, boom, camera shadows and cables differ or are absent.

**Measured across episodes.** For the four internal tape intersections, I located dark bands on either side of each crossing and compared their centerlines with [nominal and fitted projections](../../scripts/compare_reconstruction.py). Error is the median across episodes of the four-point RMS distance. These four-point results differ from the earlier six-point check that also included two outer markers.

| Frame zero group | Usable | Nominal RMS | [Lift reconstruction fit](../../configs/reconstruct_lift.yaml) RMS |
|---|---:|---:|---:|
| TA Lift | 50/50 | 35.6 px | 1.2 px |
| TA Stack | 100/100 | 35.6 px | 1.3 px |
| TA Sort episodes 0–48 | 48/49 | 37.9 px | 44.1 px |
| TA Sort episodes 49–99 | 51/51 | 22.1 px | 19.0 px |
| Archived sim, all three tasks | 113/113 | 1.9 px | 34.6 px |

Sort episode 0 opens overexposed and the threshold failed. I split the remaining Sort episodes at the largest adjacent change in the mean horizontal coordinate of the four crossings. Among usable frames the near left image crossing changes from (193.5, 108.5) to (220.5, 103.5) px between the two groups. All four shift in the same direction. This is a relative camera-to-tape change. The data cannot distinguish a moved lens, moved tape, changed crop or a combination. Lift and Stack share nearly identical framing. A single Lift-based correction would worsen early Sort. The reconstruction was fit on Lift 0, so its small residual there is in-sample. On two held-out outer landmarks the [earlier check](reconstruction.md#camera-registration) improved from 24.1 to 4.7 px.

The training [front lens code](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/simulator/lens.py) extends the radial model by its tangent beyond normalized radius 0.70 to avoid non-invertibility. The local [home map](../../scripts/check_home_lift.py) uses OpenCV's polynomial inversion. The four measured inner crossings lie in the shared central region. Lens-edge behavior merits a separate check, particularly near the outer zones.

### Why the tape can align while the gripper does not

Both logged home sessions used the verified [16 December profile](../../configs/mt01_home_front.json) at 1.0×. The [phone check](../../runs/console-v2/phone-verify-N5fRw3hT/README.md) recorded at most 1 mm strip-center error in 178 post-registration frames. It held shelf height and tilt fixed. The [three-position check](../../experiments/mt01-grasp-alignment.md#horizontal-calibration-on-16-december) found under 1 mm lateral disagreement after the pan fit, with 5.84 mm depth disagreement at the held-out position. This measures agreement at one stationary arm pose. The far gap for that placement was unmeasured.

**Derived from the actual maps.** I projected the same 3D points through the home lens followed by the remap and directly through the nominal virtual camera. The table reports nearest-output-pixel residuals. The front test uses a vertical line over (250, 2) mm. The wrist test uses (10, 0) mm in local gripper coordinates. Height and local depth have different origins.

| Front height above table | Error | Wrist local Z | Error |
|---:|---:|---:|---:|
| 0 mm | 2.0 px | −95 mm | 47.4 px |
| 14.5 mm | 0.5 px | −100 mm | 26.3 px |
| 29 mm | 2.6 px | −105 mm | 11.1 px |
| 64.5 mm | 9.4 px | −110 mm | <0.1 px |
| 114.5 mm | 20.5 px | −115 mm | 8.3 px |
| 164.5 mm | 34.0 px | −120 mm | 13.2 px |

The front plane matches a resting cube's center. The [wrist projection](../../scripts/mt01_wrist_projection.py) is accurate near the selected plane at −110 mm. Different cube faces can have different residuals in one image. A cube that travels rigidly with the hand can stay at the same wrist depth even as it rises above the table. Relative motion, sliding or rotation changes wrist parallax. About 8.7% of front output coordinates and 3.6% of wrist coordinates fall outside the respective source bounds at the saved fits. Front fill uses a constant table color and wrist fill replicates border pixels. Neither can reveal an occluded surface. These calculations are geometric examples, not measured errors in saved home RGB.

## 4. Gripper travel, contact and the home drop

**The encoder is a position sensor.** The same percentage can represent different finger separations across calibrations. The [URDF](../../guidance/track1_details/track1_reference_scripts/assets/SO101/so101.urdf) spans approximately −10° to +100° at the gripper joint. [JointDrive](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/actuator/joints.py) maps this interval linearly onto 0–100%. The saved physical ranges span 1,829 ticks on TA right, 1,773 on paired TA left and 1,343 at home. No measured aperture curve establishes equal millimeters at equal percentages.

| Data | Recorded action min–max | Median measured opening during sustained low requests with expected color in view | Samples / episodes |
|---|---:|---:|---:|
| TA Lift right | 20.29–54.03% | 31.11% | 690 / 47 |
| TA Stack right | 19.97–59.35% | 31.16% | 1,347 / 92 |
| TA Sort left | 0.61–49.51% | 27.75% | 709 / 98 |
| TA Sort right | 19.59–57.70% | 30.51% | 803 / 99 |
| Archived sim Lift | 0–92.90% | 26.92% | 341 / 43 |
| Archived sim Stack | 0–100% | 26.63% | 2,430 / 52 |

Selection uses six consecutive requests ≤21% within the same episode, sampled every fifth frame, with expected color above 5% of the wrist frame. This is a closure proxy. The 21% threshold selects different parts of each arm's range. It includes unsuccessful reaches and idle closed poses. The stronger Lift observation is at the final row of each of the 50 TA episodes. The measured median was 31.36% with a 5th–95th percentile range of 31.16–31.44%. The median final action was 20.48%. Replacing a recorded command by the measured position would erase that distinction.

### Replaying what the arm was actually asked to do

I applied the 1,762 logged Lift targets to the local collision model at 240 Hz using each recorded measurement and send time, with the fitted offsets on state and target. This test never asks the policy to choose a new action. The modeled table, drive law and cube remain assumptions. Full replays start from each first measured pose with zero velocity. Estimated initial centers in mm were (266.3, −57.0), (267.0, 22.2) and (249.7, 5.2). No target in these replays exceeded the simulator's joint bounds.

| Home Lift, initial cube included | Pan RMS | Shoulder RMS | Elbow RMS | Wrist flex RMS | Roll RMS | Jaw RMS |
|---|---:|---:|---:|---:|---:|---:|
| 12:34 · 504 commands | 0.22° | 0.97° | 1.08° | 0.74° | 0.31° | 4.01 points |
| 12:36 · 970 commands | 0.23° | 0.91° | 1.07° | 0.80° | 0.32° | 3.13 points |
| 12:39 · 288 commands | 0.20° | 0.90° | 1.18° | 0.64° | 0.25° | 2.37 points |

The full-run averages hide a larger mismatch in the 12:36 pickup. At the pre-command reading for step 341, after targeting 17% through the ascent, the results were as follows.

| Same time in the recorded sequence | Measured or simulated opening | What else was observed |
|---|---:|---|
| Physical follower | 17.65% | User observed a pickup and drop. No synchronized contact or cube height. |
| Full target replay with cube | 30.51% | Opposing loaded contacts, cube bottom estimated 108.7 mm up |
| Empty replay | 16.98% | Same targets and clock, no cube |
| Short replay from command 301 with original cube estimate | 27.12% | Opposing loaded contacts, cube bottom estimated 112.2 mm up |
| 27 short replays | 21.64–40.59% | All 27 had opposing loaded contacts at step 341. Cube bottom 96.1–118.0 mm up. |

The short tests paired each combination of −5, 0 and +5 mm on the two horizontal axes with yaw 0°, 22.5° and 45°. This is a local sensitivity test, with no probability interpretation. It assumes the cube was still near its initial position at command 301 after earlier physical motion. The physical servo response, real velocity, actual contact patch and cube pose cannot be reconstructed fully from the logs. RMS jaw error for steps 326–341 was 12.53 percentage points with the cube and 1.15 without it.

**Interpretation.** The home feedback already looked much closer to the empty replay than to simulated loaded contact. The cube might have slipped before OPEN or been caught shallowly. Calibration, compliance and contact geometry could also account for the difference. At 15.84 s the network explicitly requested OPEN. The command sequence went 17 → 27 → 37 → 46%. The log establishes that reversal. It cannot say whether it caused the drop or followed it. In a separate [paired observation experiment](../../runs/console-v2/mt06-review-MbrajiQo/probe.json), changing only the measured jaw value to 17.647% in 19 simulated five-action windows produced zero changes of sign. The feedback discrepancy alone does not explain the release.

The [released gripper decoder](https://huggingface.co/StanleyYang/so101-multitask-dagger-mt06-ensemble/blob/42c43b2590d47436a0a11063f2b0e8bc3e0efc51/gripper.py) converts successive positive predictions into targets 46 → 43 → 40 → 37 → 34 → 31 → 28 → 25 → 17% and regulates within 17–24% under continued closure. OPEN adds up to 10 points immediately. A partial close can reverse at any step. Across the three runs, 115 CLOSE predictions formed 17 intervals. All 81 reductions in requested opening followed a CLOSE prediction. The TA adapter changed zero jaw targets. In the 12:39 attempt the eighth CLOSE would have moved from 25 to 17%, but the model chose OPEN. More squeeze is not an evidence-based remedy for all three cases.

### What the physics approximates

- [Training drives](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/configs/single_arm_env.yaml) use angular position drives. Nominal stiffness, damping and force limits are (80, 8, 10) on the arm and (3, 0.08, 0.35) at the gripper. These are simulation settings. The physical closed-loop servo, gearing, load sag, quantization, backlash and supply behavior are not identified by that choice.
- Nominal jaw friction is 1.0 static and 0.9 dynamic. Cube friction is 0.9 and 0.8. The training branch varies mass, friction and gain, but those distributions are assumptions. Physical tape edges, flexible pads, cable tension and fingertip compliance are not independently validated. The simulated tape is visual geometry on a flat collider.
- The printed carrier and fixed jaw share a mesh. A combined convex collision hull can bridge empty space. The [local simulator](../../src/so101/simulator/station.py) has a separate split option. The home replay uses the ordinary combined model. The [training code](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/simulator/station.py) changes the rendered mount while preserving contact geometry. Check collision shape against the loaded jaw silhouette before treating a simulated contact as finger-pad contact.
- The simulator recognizes a grasp through loaded contacts on two links with opposing normal directions. A normal impulse above 10⁻⁸ and a negative dot product do not measure a stable pinch force. A real log has no equivalent contact label. The empty-finger home test showed the mechanism could close narrower than the cube. It established no grip under load.

## 5. Time, sensing and deployment

The [training loop](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/trainer/parallel.py#L85-L124) steps physics eight times per 30 Hz command. The actor uses history at steps −15, −10, −5 and 0. One of three networks produces the next five executed actions from a 30-step horizon. The release selector uses an episode seed. A queued command delay of 0–2 ticks can be sampled. It does not reproduce independently aged RGB streams, inference pauses or the wall-clock distance between forecasts.

| Measurement | Nominal training | Home Lift across three runs | Logged home Stack |
|---|---:|---:|---:|
| Command rate | 30 Hz | 21.55–21.67 Hz | 26.52 Hz |
| Typical interval between plans | 166.7 ms | 230.9–233.0 ms | 188.7 ms |
| Typical four-input history span | 500 ms | about 693–699 ms | about 566 ms |
| Inference at a plan boundary | Outside sim time | median 38.7–39.2 ms | median 38.3 ms |
| Front/wrist receipt skew | Same rendered state | median 10.3–12.8 ms | median 13.7 ms |
| Age from image receipt to first command using it | No physical transport | median 60–66 ms | median 60–62 ms |
| Age to fifth command | about 133 ms before any actuation lag | median 213–219 ms | median 172–175 ms |

The [Lift loop](../../guidance/track1_robot_console/scripts/lift_loop.py) sleeps for up to 1/30 s **after** reading, predicting and sending. The [general console loop](../../guidance/track1_robot_console/scripts/robot_console.py) waits only for the remaining tick. Stack can have very short send intervals after a slow prediction. Hardware timings are local to the Mac. The TA recording's 30 Hz metadata cannot establish future console throughput. Age uses the camera sample before the encoder reading. The second sample check before dispatch is only a freshness check and does not replace the input to the plan. Actual exposure-to-receipt latency is unknown.

Increment correlations give a second timing clue. I compared changes in recorded actions with changes in measured state 0–6 rows later, excluding transitions between episodes. Peak jaw lag was 3 rows for TA Lift, Stack and Sort right, 4 for Sort left, and 1 in the original simulation collections. Most TA arm axes peaked at 3–4 rows versus 2–3 in simulation. Smoothing, operator motion, clock alignment and servo response all affect this statistic. It is not a measurement of a single communications delay or a reason to add three steps indiscriminately.

**What is actually deployed.** The home Lift path rectifies the USB feed and applies the MT-06 projection and fitted joint offsets. The wrist preview precedes policy alignment. A preview screenshot therefore differs from the image used for inference. The current [local console](../../guidance/track1_robot_console/README.md) defaults to normalized values, while the MT-06 launcher explicitly requests degrees. The console logs identify the unit mode for each run. The one logged Stack attempt used the common camera preparation but lacked those Lift-specific adjustments. It is not a controlled comparison with the Lift trials. The current [home launcher](../../scripts/mt06_course_policy.py) is single-arm and rejects normalized mode. The full release supports Sort. The supplied console, this locally modified console and the eventual evaluation machine must be distinguished. A pasted home profile would carry a different motor span, a different phone and the wrong assumptions about the left arm.

## 6. Training coverage and success definitions

The [sim2real profile](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/data/domain.py#L94-L144) samples gain up to ±6% and bias up to ±6° for the arm axes, per-side mount position up to ±5 mm, jaw feedback bias up to ±2 points, joint noise up to 0.35°, stiffness and damping up to ±20%, and mass and friction multipliers up to ±30%. [Camera variations](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/data/expert_bc.py) use up to ±15 mm and ±5° per front component, ±5 mm and ±10° per wrist component, and about ±5% focal scaling. [Nominal cases](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/trainer/fast_env.py#L86-L121) are mixed in. These ranges model variability around a center. They do not establish that real joint units, wrist center, depth response or jaw contact are covered.

| Task | TA expectation | Inspected training / evaluation behavior | Reporting implication |
|---|---|---|---|
| Lift | Grasp red and raise it at least 5 cm | [Hold scorer](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/simulator/lift_env.py) requires a loaded opposing grasp and lowest cube point ≥50 mm, for 3 continuous seconds within 3 mm drift and 3° rotation of a qualifying anchor | Report initial crossing, maintained contact and sustained hold separately. The teacher has a hold phase. The student can reopen. |
| Stack | Secure, central, stable red-on-green placement | [Scorer](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/simulator/stack_env.py#L36-L68) requires prior red grasp, release, support and stability. The 5 mm centering metric is diagnostic. | An off-center placement can score. Include horizontal offset and post-release stability. |
| Sort | Both arms transport cubes to the designated zones | [Scorer](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/simulator/sort_env.py#L97-L134) tests both footprints fully inside, released, supported and stable. Separate-arm carry is tracked but does not gate success. | Check which arm carried each cube and flag pushes or one-arm solutions. |

Stack and Sort use 0.5 s dwell with linear speed ≤0.01 m/s and angular speed ≤0.2 rad/s. These are explicit simulation choices. The TA handout gives qualitative stability and placement requirements.

The earlier [seven-position home comparison](../../experiments/mt06-home.md) counted the first 5 cm crossing. All seven passed. The [extended evaluation](../../runs/console-v2/mt06-review-MbrajiQo/extended.jsonl) used recorded timings and a longer budget. Four of seven held for 3 s, three registered table contact. A simulated pause raised this to six of seven, but in the [12:36 reconstruction](../../runs/console-v2/mt06-review-MbrajiQo/alternate.jsonl) it reduced the best hold from 3.00 s to 1.21 s. These were small, single-seed comparisons with an estimated scene and a partly extended clock. They do not justify a forced hold or a stronger squeeze. A policy rerun on synthetic images can pick up earlier and follow a different trajectory from the logged target replay in section 4.

## 7. What to validate before changing training or hardware

1. **Fix the comparison pipeline first.** Preserve raw data. Pair normalized observations with exact follower spans, separate goal semantics, and report readings outside the model's valid range. Compare the projected arm pose to the demo before and after the unit conversion. Do not prescribe a physical reset from the converted mean.
2. **Fit the two wrist cameras independently.** Use fixed fingers to constrain pose and the moving finger at several openings to constrain scale. Use synchronized front observations and known cube size to constrain depth. Fit one set of episodes and report held-out fingertip and silhouette error across the other tasks and both Sort groups.
3. **Check the gripper model under load.** Compare per-arm travel versus aperture, contact onset, opening during a stable carry and response on release. Include collision hull and material sensitivity. Keep actual displacement and force separate from the network's close decision.
4. **Benchmark matched trajectories and matched observations separately.** Replay saved commands with recorded timing first, then compare policy decisions at frozen matched histories. Change one camera, the jaw input or timing at a time. In closed loop report pickup, slip, release, stable hold, table contact, centrality and per-arm carry per seed.
5. **Leave unobserved quantities open.** No additional home run is required to reproduce this report. Resolving the order of slip versus release would require synchronized evidence of the actual grasp. Physical aperture in millimeters, contact force, absolute joint zeros, rolling exposure and exact TA runtime latency remain unknown.

## Reproduction and limitations

Run from the project root using the existing home environment, raw LeRobot v3 archive, saved calibration and logs. The scripts write analysis under `runs/console-v2/sim-real-audit/`. The renderer loader on this Mac requires MoltenVK even when only CPU contacts are stepped. The scripts do not start a console, open a live camera or access a serial device.

```sh
PYTHONPATH=src:. scripts/h0/.venv/bin/python -m scripts.audit_sim_vs_real
VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json PYTHONPATH=src:. scripts/h0/.venv/bin/python -m scripts.audit_home_tracking
```

- [Archive and log analysis](../../scripts/audit_sim_vs_real.py) → [snapshot](../../experiments/records/sim-real-audit.json). Per-video numeric caches avoid repeat decoding. Unless specified, triples are 5th, 50th and 95th percentiles. Color tests use red above 65 and 40 above both other channels, or green above 55 and 24 above both others, on 8-bit RGB. No segmentation or contact ground truth is implied.
- [Target replay](../../scripts/audit_home_tracking.py) → [snapshot](../../experiments/records/sim-real-tracking.json). Uses the existing robot model and home command timing, with scene steps rounded to the nearest 1/240 s. Sweep results are conditional on this solver and initialization.
- [Interactive comparisons](../../runs/console-v2/sim-real-audit/evidence.html) run locally with images embedded. [Earlier command and camera review](../../runs/console-v2/mt06-review-MbrajiQo/MT06-review.html) contains additional release traces. The JSON snapshots and this document can be read without those local run directories. Raw footage, logs, the local HTML and model files are not included in the repository snapshots.
