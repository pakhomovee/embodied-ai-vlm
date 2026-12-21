# Home SO-101 manual check · 15 December 2026

**The elbow tracked a small downward command. The forearm dropped after torque release.** The [follow-up measurement](#downward-response-and-release) found a 32.8° change between the first torque-off reading and the resting pose. The two earlier upward Lift starts paused at a seven-tick error. Leave powered Lift on hold until release and under-load tracking have been addressed.

See the [v2 test at the supported Lift pose](mt01-console-v2.md) for the latest physical readings, the isolated elbow stall and subsequent settling.

## Initial read-only measurements

The operator moved one joint at a time with the arm supported. We recorded [9,195 encoder samples](../output/mt01-wrist/manual-check/manual-01.csv) and selected the [intervals for each joint](../output/mt01-wrist/manual-intervals.json). All six IDs responded in the expected order. The [before](../output/mt01-wrist/follower-before-calibration.json) and [after](../output/mt01-wrist/manual-check/follower-after-check.json) readings matched on model, ID, operating mode, homing offset, limits and torque state. All six reported torque off. This first stage used only reads. We installed the reviewed limits later, after approval. We saved numbers only from these camera checks.

| ID | Joint | Manual observations in ticks | Resting reading at the second cube |
|---|---|---:|---:|
| 1 | Base rotation | 804–3498 | 2061 |
| 2 | Shoulder lift | 880–3256 | **875** |
| 3 | Elbow | 777–2961 | **2966** |
| 4 | Wrist bend | 874–3204 | 2874 |
| 5 | Wrist twist | Movement verified, no stop sweep | 2114 |
| 6 | Gripper | 2061–3398 | 2326 |

[Joint illustration](../output/mt01-wrist/joints.svg) · [Offline candidate](../output/mt01-wrist/follower-candidate.json) · [Range analysis](../scripts/follower_ranges.py)

The endpoint estimate takes the median of a sustained hold near each extreme. The first gripper opening reached 2667, below an earlier reading of 2766. A second free opening reached about 3400. The wrist twist uses the full 0–4095 convention in [LeRobot 0.6.1](https://github.com/huggingface/lerobot/blob/v0.6.1/src/lerobot/robots/so_follower/so_follower.py#L126-L157). Rotating the whole wrist during the grid checks was useful because the encoder readings captured that rotation.

**Do not install the candidate.** The shoulder and elbow each went five ticks outside the estimated interval at rest. The first cube check also had the elbow six ticks above its estimate. These small differences flag a limit estimation problem. They do not explain the much larger camera discrepancy by themselves. Widening the limits would leave the angle references unverified.

## How well the cameras agree

We used the existing 96% print, nominal pitch 21.12 mm, with the original 640 × 480 USB lens calibration. The iPhone established the grid positions on the table. The wrist camera captured [seven poses](../output/mt01-wrist/manual-check/wrist-board-01.jsonl) with the paper across the table and [five more](../output/mt01-wrist/manual-check/wrist-board-02.jsonl) after the paper turned 90°. The iPhone rechecked the second board position at the end. Its estimated center changed by less than 0.1 mm.

| Prediction of the 12 wrist views | Grid corner RMS error |
|---|---:|
| Solve each camera pose from that view's own corners | 0.57 px |
| Use midpoint of each measured joint range and previous mount | 106.04 px |
| Use encoder center at 2047.5 ticks and previous mount | 66.68 px |
| Fit four joint references and one camera pose together | 8.87 px |
| Fit on 11 views and predict the omitted view, repeated 12 times | 12.49 px |

The worst omitted pose had 25.78 px RMS error. A small error when solving the camera from the board itself only establishes that the corners fit a camera model. Predicting from the encoders is harder. The wrist roll reference and the camera rotation can compensate for one another. We fixed the roll reference at 2047.5 ticks for this diagnostic. The resulting pose may absorb errors in arm geometry, base placement and the overhead view. It also projects the fixed fingertip about 24 px from its approximate annotation.

Neither cube test was used for fitting. Each used the median of 20 stationary samples. Coordinates are in millimetres from the chair edge and centerline, with positive lateral distance to the left as seen from the chair.

| Check | iPhone cube center | Wrist error using range midpoints | Wrist error after fitting | Equivalent displacement on table |
|---|---:|---:|---:|---:|
| [Lift center](../output/mt01-wrist/manual-check/center-check.json) | (249.0, +2.4) | 166.1 px | 14.4 px | 5.6 mm |
| [Stack red](../output/mt01-wrist/manual-check/offset-check.json) | (247.6, +48.2) | 162.5 px | 16.1 px | 6.4 mm |

The last column describes how far a virtual 29 mm cube would have to move horizontally to match its measured wrist silhouette. No grasp or placement was attempted. The lateral residual changed direction between the two checks, so shifting the tape by a fixed amount would be misleading.

## What changed in simulation

We replayed the same ten home starts with the same [adapter](../output/mt01-wrist/home-corrected.safetensors), base checkpoint, lens, scene and 390-tick budget per trial. Only the simulated wrist pose changed. The simulated joint references stayed fixed.

| Camera pose | Lift completed | Stack grasped red | Stack completed |
|---|---:|---:|---:|
| Previous estimate | 3/5 | 5/5 | 1/5 |
| [Pose from the combined fit](../output/mt01-wrist/manual-check/sim-camera.json) | 3/5 | 5/5 | 0/5 |

[Paired results by layout](../output/mt01-wrist/manual-check/sim-results.csv) · [Earlier fine-tuning](mt01-wrist.md#home-simulation)

On layout 3 the final horizontal offset rose from 4.59 to 92.88 mm. Across the new runs the closest Stack finish was 21.91 mm. The small sample shows sensitivity to wrist pose. It cannot establish the true mount or predict physical success. The existing weights and default camera file remain unchanged.

### When the simulated Stack attempts failed

Replaying with `--trace-stack` reproduced every outcome in the ten-trial run exactly. The [phase summary](../output/mt01-wrist/manual-check/stack-phases.csv) uses the 30 Hz control samples. For this comparison, carry begins when the simulator reports a grasp and the bottom of red is at least 20 mm up. Release means the simulator reports the arm clear of the cubes. A request to close records the policy's intent, without implying a particular jaw opening or force.

| Layout and control samples | Closest offset during carry | First release after carry began | Policy intent at release |
|---|---:|---:|---|
| [0](../output/mt01-wrist/manual-check/stack-0-trace.csv) | 88.85 mm | Step 103 | Close |
| [1](../output/mt01-wrist/manual-check/stack-1-trace.csv) | 33.96 mm | Step 105 | Open |
| [2](../output/mt01-wrist/manual-check/stack-2-trace.csv) | 8.25 mm | Still grasping at timeout | — |
| [3](../output/mt01-wrist/manual-check/stack-3-trace.csv) | 84.74 mm | Step 137 | Open |
| [4](../output/mt01-wrist/manual-check/stack-4-trace.csv) | 73.42 mm | Step 81 | Close |

Across all 1,950 sampled steps, red never met the 5 mm centering threshold or registered support from green. On layout 2 it came closest with its bottom still 63.54 mm above the table. The other four attempts lost contact well away from the destination. Prioritize grip retention during transport and steering toward green. An adjustment to the release point alone would miss these failures.

## Side photo of the resting arm

The [before](../output/mt01-wrist/manual-check/side-before-01.json) and [after](../output/mt01-wrist/manual-check/side-after-01.json) readings matched across all six joints. The [first iPad view](../output/mt01-wrist/manual-check/side-oblique.json) was taken from above the hinge plane. The projected elbow angle is about 90° in the arm model, compared with 89° from the fitted grid and 96° from the travel midpoints. Perspective affects this estimate. The two tape edges converge in the photo, so neither provides a reliable horizontal reference for shoulder tilt.

The [offline calculation](../scripts/check_side_pose.py) uses the center of the shoulder, elbow and wrist screw patterns in that order. At zero joint angles the vectors between hinge centers in the course arm model are inclined 76.03° and 2.21° above horizontal. The shoulder turns the first vector and the sum of shoulder and elbow angles turns the second. Taking the difference cancels a roll of the iPad. It does not remove perspective distortion. The course model predicts an elbow 7.9 mm above shoulder level with the grid-derived angles and 1.8 mm below it with the midpoint settings.

### Level iPad views

The [next register check](../output/mt01-wrist/manual-check/side-after-02.json) still showed the same six positions. The two lower views used the center bores at shoulder and elbow and the mean of the four wrist fasteners. The long tape edge visible on the right approximates the horizontal. Both photos show the same folded pose. They check repeatability across viewpoints, without testing a second pose.

| Folded arm at shoulder 875 and elbow 2966 ticks | Shoulder | Elbow | Elbow height relative to shoulder |
|---|---:|---:|---:|
| [IMG_0163](../output/mt01-wrist/manual-check/side-163-check.json) | −108.9° | 90.2° | −10.0 mm |
| [IMG_0164](../output/mt01-wrist/manual-check/side-164-check.json) | −108.3° | 90.5° | −8.7 mm |
| Previous joint and camera fit | −100.0° | 88.9° | +7.9 mm |
| Manual travel midpoints | −104.9° | 96.4° | −1.8 mm |

These are model-relative angles inferred from the projected link directions. The shoulder difference from the grid fit is about 8.6°. Both side views place the elbow below the shoulder. The discrepancy is too large to explain by the five-tick endpoint difference, which corresponds to roughly 0.44°. Never use these folded angles as position commands or change the simulated joint limits to match a photograph.

The [timed log](../output/mt01-wrist/manual-check/side-timed-01.csv) recorded 3,359 position readings during the second pose check. The [final snapshot](../output/mt01-wrist/manual-check/side-after-03.json) confirmed unchanged settings and torque off on all six motors. For a photo taken during that interval, match its original timestamp including UTC offset to the log. The analysis checks for stable readings on both sides of the shutter time. The difference between poses tests how far each joint actually moved without assuming its zero angle.

### Raised pose

Both photos matched the same six encoder values. [IMG_0169](../output/mt01-wrist/manual-check/side-169-check.json) matched 21 samples and [IMG_0170](../output/mt01-wrist/manual-check/side-170-check.json) matched 20, each with zero spread during the shutter window. Across the two poses the encoders indicated +107.34° of shoulder motion and −93.63° at the elbow. The side images gave +109.21° and −92.29° in the first raised view, +105.94° and −91.73° in the second. The directions agree. The largest discrepancy in *change* was 1.90°. These are approximate side projections with perspective error. A constant angle bias cancels in this comparison.

## Installed home profile

On 15 December, after operator approval for calibration writes only, we installed **home_right** for the home follower. The active file is `~/.cache/huggingface/lerobot/calibration/robots/so_follower/home_right.json`. This is a home-specific travel calibration. Do not copy it to a TA arm.

The [course console](../guidance/track1_robot_console/scripts/robot_console.py#L233-L247) requires a saved profile matching the physical servos. Initially that directory was empty. The [original comparison](../output/mt01-wrist/manual-check/console-comparison.json) showed that the early median-based candidate differed from the stored limits for five motors.

We preserved all original homing offsets and wrist-roll limits. The [calibration utility](../scripts/calibrate_home_limits.py) used the minimum and maximum readings across both guided recordings, with 12,554 samples in total. The original offsets were unchanged throughout, so both logs used the same encoder coordinates. We checked for discontinuities, repeated endpoint readings and agreement with the hand-verified intervals. This was a limits-only update through the LeRobot bus. We did not perform a new half-turn homing or run the standard robot connection routine.

| Motor | Stored minimum | Stored maximum |
|---|---:|---:|
| Base rotation | 803 | 3500 |
| Shoulder lift | 875 | 3257 |
| Elbow | 772 | 2969 |
| Wrist bend | 872 | 3206 |
| Wrist twist, unchanged | 0 | 4095 |
| Gripper | 2057 | 3400 |

[Original profile](../output/mt01-wrist/manual-check/original-lerobot-profile.json) · [Installed copy](../output/mt01-wrist/manual-check/installed-home-right.json) · [Independent readback](../output/mt01-wrist/manual-check/post-calibration-readback.json) · [Fresh LeRobot session](../output/mt01-wrist/manual-check/lerobot-readback.json)

All six positions, offsets and operating modes matched the pre-write backup. Register locks were restored and torque remained off. A fresh LeRobot 0.6.1 process loaded the saved profile and reported `is_calibrated=True`. This verifies the match between software and hardware. It leaves the physical joint references relative to the simulated arm to be checked. The project LeRobot environment required feetech-servo-sdk 1.0.0, pyserial 3.5 and deepdiff 8.6.2 in addition to the base installation.

## Stationary Lift test

The [20 camera pairs](../output/mt01-wrist/manual-check/lift-live.csv) put the cube center at (247.65, 2.21) mm, about 2.36 mm from the Lift target. Using the earlier combined grid fit, the [wrist projection error](../output/mt01-wrist/manual-check/lift-live-check.json) was 10.65 px or 3.78 mm of equivalent table displacement. Using the installed joint midpoints and the original mount directly produced 156.57 px error. The estimated joint and camera corrections were left offline.

The [input test](../scripts/check_home_lift.py) collected five additional pairs and read the stationary arm. It closed the camera streams and USB port before calling MT-01 with the corrected home adapter. Each pair repeats four times to represent the first decision of an episode. Only numbers were saved. The [first run](../output/mt01-wrist/manual-check/lift-shadow.json) produced finite outputs, with wrist bend at 57.05°, 2.57° below the console's starting window. The auxiliary predicted cube location on the front image was a median 22.65 px from the measured red region with raw RGB and 41.36 px with the earlier simulation color adjustment. This is diagnostic information, not a physical grasp error.

After the operator adjusted the arm by hand, wrist bend read 66.02°. Shoulder lift and elbow flex also changed by +17.49° and −11.16°. All five [adjusted samples](../output/mt01-wrist/manual-check/lift-adjusted.json) passed the reference console's [starting-pose function](../guidance/track1_robot_console/scripts/robot_console.py#L95-L108) offline. The median front-image error was 25.59 px on RGB and 50.48 px with simulated color adjustment. Keep that adjustment out of the default live path until tested on more scenes. These are five stationary input checks, with no grasp attempts.

The [adjusted two-camera measurements](../output/mt01-wrist/manual-check/lift-adjusted.csv) place the red cube at (247.35, 2.21) mm. Its measured center changed by only 0.29 mm. The [wrist discrepancy](../output/mt01-wrist/manual-check/lift-adjusted-check.json) rose to 18.04 px, equivalent to 8.50 mm on the table. The tape and cube can stay in place. The increase with pose warrants checking the wrist-to-gripper geometry near pickup before autonomous motion. This does not measure a grasp miss.

The [Reset routine](../guidance/track1_robot_console/scripts/robot_console.py#L361-L378) enables holding torque and can open the gripper and move multiple joints. Do not use Reset as a calibration test.

## Supervised movements

The operator removed the cube, checked clearance and held the local button for each movement with the power cutoff within reach. The [test utility](../scripts/home_motor_check.py) addressed one motor per run. It had no return stroke and ran independently of the policy. Its fixed starting positions apply only to these two tests on this home follower.

| Test | Start → goal in ticks | Measured at end of test | Other five encoders |
|---|---:|---:|---|
| [Gripper opening, ID 6](../output/mt01-wrist/manual-check/gripper-pulse-01.json) | 2323 → 2367 | 2363, about 3.5° of motor rotation | Unchanged over 97 samples |
| [Wrist upward, ID 4](../output/mt01-wrist/manual-check/wrist-pulse-01.json) | 2790 → 2760 | 2764, about 2.3° upward | Unchanged over 69 samples |

Both movements ended within the five-tick tolerance. The operator confirmed both directions. The [independent readback](../output/mt01-wrist/manual-check/after-pulses.json) showed the wrist settled one tick further at 2763. All six reported torque off. Operating modes, offsets and limits matched the installed calibration. The two tested motors retained reduced speed and torque limit settings in RAM (raw values 50 and 100) until power cycling. No calibration writes were made during these checks.

Using this final snapshot, the [console's starting-pose check](../guidance/track1_robot_console/scripts/robot_console.py#L95-L108) passed for Lift on all six readings. No Reset or policy movement was run.

## Pickup view and Lift replay

The arm stayed in the resting pose after the wrist test. In two [read-only](../scripts/check_pickup_view.py) captures of 20 pairs each, the iPhone put red at (249.71, 2.94) mm, about 1 mm from the Lift target. The wrist saw the center of the red silhouette at (435.46, 242.27) and (435.49, 242.28) px. Both captures put the top of the fixed finger at (255.5, 309) px after lens correction. This is a repeatability check in one pose. The jaws never surrounded the cube.

The [new fit](../scripts/fit_pickup_view.py) gives the fingertip landmark the same weight as one complete checkerboard view. It uses the 12 earlier board poses, the fixed tip from the CAD model and the tip observation from the [first capture](../output/mt01-wrist/manual-check/pickup-01.json). All cube positions were excluded from fitting. The [second capture](../output/mt01-wrist/manual-check/pickup-02.json) repeats the same pose. The two fits differ most at the fingertip.

| Measurement | Board only | Board and fixed tip |
|---|---:|---:|
| Fixed fingertip discrepancy | 23.62 px | 3.01 px |
| Held-out board RMS | 12.49 px | 12.34 px |
| Red at the current Lift start | 8.05 mm | 2.16 mm |
| Red before the two motor tests | 8.50 mm | 2.35 mm |
| Earlier Lift pose | 3.78 mm | 6.29 mm |
| Earlier folded center pose | 5.57 mm | 11.26 mm |
| Earlier offset cube | 6.38 mm | 3.88 mm |

These millimetres are the equivalent horizontal shift of a simulated cube that matches the observed silhouette. They do not measure where the physical fingers would land. The model still relies on an approximate CAD landmark. Green was initially obscured, then cropped at the right edge of the wrist view. Its [visible edges](../output/mt01-wrist/manual-check/pickup-green.json) differed from the revised prediction by 11–14 px. No green centroid was inferred. The [comparison](../output/mt01-wrist/manual-check/anchored/comparison.json), [fit](../output/mt01-wrist/manual-check/anchored/fit.json) and [simulated mount](../output/mt01-wrist/manual-check/anchored/sim-camera.json) remain separate from the installed profile.

### A single correction across six simulated setups

The [replay](../scripts/replay_pickup.py) starts each virtual arm from the same encoder snapshot. For each combination of joint references and wrist mount, it tests red alone at its measured center and at two nearby displacements, (+8, −3) and (−8, +3) mm. Only the angle convention changes within each pair. The existing MT-01 home adapter, color processing, cube size, initial geometry and 390-tick limit stay fixed. Success requires a simulated grasp and the bottom of the cube reaching 50 mm above the table.

| Simulated joint reference | Wrist mount | Console angles | Fixed correction |
|---|---|---:|---:|
| Console | Original | 3/3 | 3/3 |
| Board | Board | 0/3 | 3/3 |
| Board | Original | 3/3 | 3/3 |
| Board | Board and tip | 2/3 | 3/3 |
| Board and tip | Board and tip | 2/3 | 3/3 |
| Board and tip | Original | 1/3 | 3/3 |
| **Total** | | **11/18** | **18/18** |

The [first](../output/mt01-wrist/manual-check/near-lift-02/results.jsonl) and [second](../output/mt01-wrist/manual-check/near-lift-03/results.jsonl) groups establish the baseline. In an intermediate [nine-case check](../output/mt01-wrist/manual-check/near-lift-04/results.jsonl), giving the policy the simulator's exact angle reference raised success from 4/9 to 9/9. The [fixed comparison](../output/mt01-wrist/manual-check/near-lift-05/results.jsonl) instead uses one estimate from the board and tip for all 18 cases. The simulated observation and target conversions are inverse to each other. The gripper percentage stays unchanged. Tests check that the physical starting geometry matches across each pair.

These are paired sensitivity tests on three nearby placements, with shared data and assumptions. They establish neither a physical success rate nor generalization across the table. The fit can absorb camera or base errors into apparent joint angles. No correction was written to the servos or connected to the live controller. No model weights changed.

### Front camera comparison

With only red remaining, the [stationary inference check](../output/mt01-wrist/manual-check/lift-pickup-shadow.json) read five pairs, disconnected the cameras and motor port, then evaluated the same frames under both angle conventions. The pose passed the console's starting tolerance. Every first five-step prediction favored keeping the jaws open. All six torque readings were off. No action was sent.

The model also predicts the front image location of red. Comparing that prediction with the observed color region gave a median discrepancy of 28.74 px using the fixed correction. For context, the [same adapted model on 50 archived physical Lift starts](../output/mt01-wrist/manual-check/lift-real-starts.csv) had a median of 2.23 px and a 95th percentile of 4.50 px. This diagnostic cannot measure a grasp error or identify its cause by itself.

In a [second matched five-pair comparison](../output/mt01-wrist/manual-check/lift-border-shadow.json), 34.7% of the front remap fell outside the phone image. With the fixed angle correction, black fill produced 28.63 px median error, neutral fill 25.89 px, the simulator crop with neutral fill 32.71 px, and the simulator color adjustment on the original remap 50.10 px. The background accounts for only part of the gap. Keep these options experimental. Next compare the red cube's scale, contrast and the arm's apparent position against recorded Lift inputs before any powered approach.

## First physical Lift attempt

On 15 December, the operator held the local button for [one limited policy target](../scripts/try_home_lift.py). MT-01 used the existing home wrist adapter, registered iPhone RGB, rectified USB wrist RGB and measured console angles. Neither the experimental angle correction nor the simulation color adjustment was active. The controller used the red region as a scene check. The network predicts joint targets directly. Its auxiliary location output is never converted into motor positions.

The [trial log](../output/mt01-wrist/manual-check/lift-first-01.json) records 116 samples. The controller divided one target into 14 increments and limited the jaw opening. It paused after increment four. The elbow remained at 2841 ticks while its intermediate goal was 2834. The seven-tick difference exceeded the six-tick threshold for proceeding. Wrist bend changed by four ticks and the jaw opened by six ticks. The other four readings held steady. The operator saw a small movement and a stop. The test ended before a grasp.

The original error text “Window stalled” combined two time checks. The final sample at 2.0899 seconds was just before the 2.1-second deadline. Consecutive samples were at most 28.8 ms apart. The log supports a tracking timeout and does not establish a frozen window. The revised code distinguishes the two timeouts without relaxing either limit.

The [separate readback](../output/mt01-wrist/manual-check/after-first-lift.json) confirmed torque off, unchanged mode, limits and offsets. All six retained [temporary settings](../output/mt01-wrist/manual-check/first-lift-settings.json) of speed 50 and torque limit 100 in raw register units. The elbow reported a one-tick dead zone in both directions. The cause of the tracking error remains unconfirmed. No retry or increase in force was made.

## Full-mode Lift attempt

The operator returned the arm by hand to a stable pose inside the Lift starting window, then held the local button for one [full-mode attempt](../output/mt01-wrist/manual-check/lift-full-01.json). The version used for this recording allowed up to 13 seconds including startup. It required the first motion to track before continuous policy updates could begin. See the [subsequent change to full mode](#revised-lift-evaluation).

The policy requested elbow position 2817 from 2841 ticks. The controller advanced the intermediate target to 2834, where the seven-tick lag exceeded its six-tick threshold. The elbow encoder remained at 2841 across all 114 samples, including 97 samples over 1.61 seconds with the intermediate target fixed. Reported load rose from zero to 60–68 raw units. Supply read 11.9–12.0 V, temperature 32–33 °C and status zero. The wrist and gripper each moved six ticks. The 2.1-second startup deadline ended the attempt before a grasp.

The tracking threshold belongs to the local controller. The measurements alone cannot distinguish the effects of small target increments, available torque, friction or mechanical interference. The [independent readback](../output/mt01-wrist/manual-check/after-full-lift-01.json) matched the installed offsets, limits and modes, with torque off on all six. The attempt ended without an automatic return, force increase or retry.

## Elbow tracking check

The original [local ramp](../scripts/try_home_lift.py#L220-L234) split a 24-tick request (2.11°) into 14 increments. In both attempts the servo confirmed goals of 2841, 2839, 2838, 2836 and 2834. Its encoder stayed at 2841. The controller waited at increment four because the lag exceeded six ticks. The remaining ten increments, including the final goal of 2817, never reached the motor. The full run timed out during startup. The [course console](../guidance/track1_robot_console/scripts/robot_console.py#L306-L318) sends a policy target through the follower API and does not contain this local startup check. The same timeout is specific to our test software.

The [full run](../output/mt01-wrist/manual-check/lift-full-01.json) showed median raw elbow load of 0, 28, 32, 48 and 64 at successive goals. Velocity stayed zero. The [earlier upward wrist test](../output/mt01-wrist/manual-check/wrist-pulse-01.json) first showed movement at an eight-tick goal offset. The Lift ramp stopped at seven ticks on the elbow. This comparison illustrates how a healthy joint can remain still during small commands. It does not establish an elbow threshold.

The [manual log](../output/mt01-wrist/manual-check/manual-01.csv) recorded 2874 → 2840 → 2807 ticks around 242.2 seconds, crossing the requested interval by hand. Both goals were inside the installed 772–2969 range. The [read-only check after power returned](../output/mt01-wrist/manual-check/elbow-readback-01.json) found matching firmware, P/I/D (32/0/32), startup force (16), one-tick dead zones and protection settings on all six motors. All reported status zero and torque off. The elbow was stationary at 2920, 79 ticks away from the previous Lift start. The temporary speed and torque limit had returned to 0 and 1000 from 50 and 100 during Lift.

### Gravity at the full Lift start

The [offline calculation](../scripts/check_lift_elbow.py) uses the [course model](../guidance/track1_details/track1_reference_scripts/assets/SO101/so101.urdf) and the recorded starting positions. SAPIEN and an independent calculation from the link masses and centers of mass agreed within 0.001 N·m. The table shows magnitudes. Gravity opposes the requested elbow movement.

| Joint angle reference | Elbow holding torque | Wrist bend holding torque | Elbow / wrist |
|---|---:|---:|---:|
| Installed travel midpoints | 0.374 N·m | 0.040 N·m | 9.36 |
| Board fit | 0.388 N·m | 0.053 N·m | 7.35 |
| Board and fingertip fit | 0.389 N·m | 0.054 N·m | 7.26 |

This estimate assumes a freely suspended arm with empty jaws. The model gives the camera negligible mass and omits cable forces, friction and any support from the table. Raw load and torque-limit readings do not establish the torque delivered at the joint. The evidence favors insufficient effort to start the elbow against gravity and friction during these small commands. It cannot establish that the cap was reached or rule out interference or a drive fault.

### Downward response and release

The [manual movement](../output/mt01-wrist/manual-check/elbow-manual-01.csv) took the elbow from 2920 to 2030 ticks with torque off. After the operator lowered the arm, [preflight rejected the changed pose](../output/mt01-wrist/manual-check/elbow-pulse-01.json) before any motion. The [next manual recording](../output/mt01-wrist/manual-check/elbow-manual-02.csv) showed the elbow steady at 2284 ticks. The operator confirmed at least 5 cm clearance and held the local button for one downward check with an empty gripper.

| Phase | Goal | Elbow encoder | Evidence |
|---|---:|---:|---|
| Before motion | 2284 | 2284 | Only ID 3 enabled for this check |
| End of the [recorded motion](../output/mt01-wrist/manual-check/elbow-pulse-02.json) | 2296 | 2295 | 11 of 12 ticks, peak tracking error 2 ticks, other five positions unchanged over 33 samples |
| First reading after release | Last request 2296 | 2295 | All six torque flags off |
| [Later resting readback](../output/mt01-wrist/manual-check/elbow-rest-01.json) | 2296 | 2668 | All torque flags off, no status errors, stable across 12 samples |

The operator saw the forearm drop after the small movement. The check released torque automatically on exit even while the button was held. Gravity after release is the likely explanation. There is a gap between the readings, so the exact trajectory is unknown. The net elbow change across that gap was 373 ticks (32.79°). The shoulder also changed by −35 ticks (−3.08°). The goal register still held 2296, 32.70° from the later position. No larger downward command was issued. The downward response establishes tracking with gravity assisting. It leaves upward drive under load unverified.

The elbow-only button has been removed. At the time of this trial the [local Lift runner](../scripts/try_home_lift.py) unconditionally released torque when the operator let go. See [monitored position hold](#monitored-position-hold) for the later change. The [course console](../guidance/track1_robot_console/scripts/robot_console.py#L437-L464) disconnects with torque release disabled and offers a [separate release operation](../guidance/track1_robot_console/scripts/robot_console.py#L399-L418). Its Lift path also [configures the follower](../guidance/track1_robot_console/scripts/robot_console.py#L379-L397), so changing runners would change multiple variables.

Before another powered trial, address both failure modes.

1. Provide mechanical support that catches the forearm on loss of power without a hand in its path. Verify the arm and mount after the drop. For normal completion, plan a supervised stop in a supported position before releasing torque. Preserve immediate emergency cutoff. Check the actual pose and initialize goals from fresh positions before any future enable.
2. With the forearm load supported independently, first check whether the same small upward command tracks at the existing reduced settings. If it does, characterize the effort needed under load before choosing controller limits. If it still stalls, investigate binding, cable interference and the drive. The logs do not justify simply raising the cap, widening the tracking threshold or retraining the policy.

Reproduce the comparison offline with `.venv/bin/python -m scripts.check_lift_elbow` from the repository root.

## Revised Lift evaluation

The [full runner](../scripts/try_home_lift.py) now hands off to the [feedback controller](../scripts/lift_episode.py) immediately after verifying the initial hold. The default one-target diagnostic keeps its 14 increments. In full mode the first prediction screens the direction, opening and joint travel. A prediction inside the checkpoint's allowed step size can be shortened to fit the initial travel bounds. It is never amplified. The controller gets a new prediction before moving, then uses five proposals per inference with four observations spaced five control steps apart. The target cadence is 30 Hz. The live deadline remains 13 seconds including startup.

The five arm joints advance proportionally so a small shoulder adjustment and a larger elbow adjustment can follow the same reach. The jaw has its own decoder. A seven-tick lag allows at most one more tick in that direction. At eight ticks all goals hold while feedback and inference continue. Above six ticks a joint has 0.35 seconds to show progress toward its goal. Above ten ticks the controller stops immediately. The jaw cannot close until the measured elbow has moved at least ten ticks upward. The speed and torque settings are unchanged. [Tests](../tests/test_try_home_lift.py) use the saved first prediction with simulated encoders that either start moving at eight ticks or stay stationary.

### Monitored position hold

The local [one-step Lift button](../scripts/test_live_lift.py) and [full Lift button](../scripts/try_home_lift.py) now use [a monitored hold](../scripts/lift_pause.py) after verified startup. The independent startup and wrist checks retain their original shutdown behavior. These changes have only been tested against a simulated servo bus. The elbow still needs an on-site check of upward tracking and support on loss of torque before powered Lift.

| Event | Local Lift behavior |
|---|---|
| Normal mouse release or end of the attempt | End the policy. Verify all six drives and sample the current positions. Replace outstanding targets once, then check their readback and monitor position, voltage, temperature, status and torque flags. |
| Window says **POLICY STOPPED / TORQUE ON** | Stay clear. The controller checks position and drive feedback continuously for at least five seconds. The countdown ends with a prompt. There is no automatic restart or timed release. |
| Prompt to verify support | From outside the workspace, check that the existing mechanical support is in place and the load is secured. Never reach in or catch the powered arm by hand. Only then press **S** and follow with **D** within five seconds. Early presses are discarded. Expiry returns to the prompt with torque on. The program checks all six torque flags on shutdown. |
| Escape, Q, window closure, interrupted startup or a detected fault | The runner requests torque off and attempts to verify it. A stall still follows the fault path. The arm or cube can drop. |

Keep the independent catch and physical cutoff in place. Software cannot guarantee a hold or shutdown if power, communication or the process fails. The later read-only settling samples can reveal a delayed drop. They cannot catch the forearm. The [offline tests](../tests/test_lift_pause.py) exercise the position hold and fault paths without opening a motor port.

### Paired simulation

The [twelve rollouts](../output/mt01-wrist/manual-check/lift-control-sim-07.jsonl) used the same home adapter, fitted wrist camera and measured starting pose. Each combination used the recorded red cube center and two nearby placements. Each simulated run had 390 control ticks. The fitted angle convention adjusts the policy input and inverts the change on output. It remains an offline comparison.

| Simulated command handling | Console angles | Fitted angles |
|---|---:|---:|
| Revised home controller | 0/3 | 0/3 |
| Checkpoint's original action limits | 2/3 | 3/3 |

All six home runs tracked the elbow, made 78 predictions and used the full 13 seconds. None requested jaw closure. In the five successful reference runs, at least one arm target changed by more than two encoder ticks on 289 of 304 control steps. These were requested position changes. The model was identical across the two rows. The comparison points to a mismatch in command timing and size, without identifying a suitable speed or torque for the physical arm. The reference path has no motor output.

Run the [offline comparison](../scripts/replay_lift_control.py) from the repository root with a fresh output file.

```sh
PYTHONPATH="$PWD/src:$PWD" scripts/h0/.venv/bin/python -m scripts.replay_lift_control \
    --out runs/lift-control-comparison.jsonl
```

## Course console on the home Mac

The [MT-01 policy](../scripts/mt01_course_policy.py) implements the course single-arm interface. It uses the home wrist weights, raw RGB after camera rectification, and the console's measured joint angles. It replans every five calls, keeps four observations spaced five calls apart, and decodes each gripper decision from the current measured opening. It returns one absolute target per call. The project wrappers explicitly select degrees with the unmodified v2 package.

The recorded Lift check passed with the virtual follower. This verifies the interface and a single prediction. An additional replay used 16 recorded image pairs with a fixed saved joint state and checked the four history samples. Neither test measures physical performance. The course start check accepted the saved Lift start. The post-drop snapshot failed with the shoulder at −31.56° against −89.46° ±18°. The saved elbow goal was 2,296 ticks and its measured position was 2,668. Read these again before planning any motor startup.

Run the recorded check from the project root with the course video dependency PyAV available in the Python environment. On this Mac the test used a cached copy of PyAV 19.0.2. The optional cache path below is specific to this Mac. OpenCV and PyAV issued duplicate FFmpeg class warnings in the recorded test. The live Mac check uses a separate FFmpeg process and does not import PyAV.

```sh
export PYTHONPATH="$PWD/src:$PWD"
cached_av="$HOME/.cache/uv/wheels-v8/pypi/av/19.0.2-cp312-abi3-macosx_14_0_arm64"
if [ -d "$cached_av/av" ]; then export PYTHONPATH="$PYTHONPATH:$cached_av"; fi
scripts/h0/.venv/bin/python guidance/track1_robot_console/scripts/robot_console.py \
    scripts/mt01_course_policy.py --headless --simulate --task lift --operation check --no-normalized --log-dir runs/console-v2
```

The [replaced phone procedure](../wiki/simulation/iphone-alignment.md#after-putting-the-phone-back) passed on the home table. The user reported a −0.29° rotation correction and median strip center errors of +1, −1, +1 and −1 mm for A through D. The guide independently reacquired the table after reopening the stream. It could not verify one end of A. These readings support keeping the existing camera calibration for the next input check.

For the [Mac input check](../scripts/check_course_home.py), close the preview first. [Check Lift Cameras.command](../Check%20Lift%20Cameras.command) runs the second command below. Both commands have no serial access. The paired check reports frame receipt times, overhead target alignment and whether the wrist contains a sizable red region. Occlusion can hide red at some poses. These measurements do not establish grasp accuracy.

```sh
export PYTHONPATH="$PWD/src:$PWD"
scripts/h0/.venv/bin/python -m scripts.check_course_home
scripts/h0/.venv/bin/python -m scripts.check_course_home --cameras
```

The operator's paired check on 15 December returned five fresh pairs. The iPhone saw red aligned in all five, and the USB view contained a red region in all five. Maximum frame receipt time difference was 31.1 ms. The rotation correction was −0.28° with tape offsets of +1, −1, 0 and −1 mm from A through D.

Only the separate `--port` option requests a follower connection. [Check Lift Inputs.command](../Check%20Lift%20Inputs.command) selects the known USB port and writes a local text report in `output/mt01-wrist/manual-check/console-lift-*`. It uses the course `check` path and the local `home_right` profile, verifies torque off, compares measured positions with goal registers and checks the starting pose. It rejects Run, Reset and Release.

### First live course input check

The [15 December read-only check](../output/mt01-wrist/manual-check/console-lift-mmXvf3) passed on LeRobot 0.6.1. The course README lists 0.7.0 as its tested version. Both views passed the red checks on all five pairs, with a maximum receipt time difference of 32.0 ms. All six torque flags were off both before and after the readings. The starting pose passed the course tolerances. The console computed one target and sent none.

| Joint | Measured ticks | Nearest calibrated endpoint | Distance in ticks | First proposal in ticks |
|---|---:|---:|---:|---:|
| Shoulder lift | 886 | 875 | 11 | 928 |
| Elbow flex | 2966 | 2969 | 3 | 2943 |

The last column comes from the installed LeRobot conversion applied offline. The first proposed change was +3.74° for shoulder lift and −1.95° for elbow flex before conversion to integer ticks. Both moved away from the nearer endpoint. The starting shoulder angle was −103.74°, outside the checkpoint's target interval even though it passed the course start check. The proposed shoulder target was at the checkpoint lower bound of −100°.

All six goal registers read zero. Five zeros were outside the calibrated intervals. The old diagnostic subtracted the measured elbow count from zero and displayed −260.75°. This was an invalid comparison for evaluating motion. The revised report suppresses the angle for an out-of-range elbow register and shows distances to calibrated endpoints.

An offline trace with a fake bus and the installed LeRobot configuration routine exercised [the stock Lift startup](../guidance/track1_robot_console/scripts/robot_console.py#L379-L397). [The configuration wrapper](../guidance/track1_robot_console/scripts/robot_console.py#L145-L155) requested torque on for all six joints before the first run observation, with no preceding position goal write. The trace establishes the order of software calls. It does not show how the physical servo firmware treats zero goals when enabled. Leave Run and Reset unused until the initial hold and the response to losing support have been verified separately.

### Supported reset and policy test

The last manual adjustment left wrist bend at 54.33°, below the Lift lower tolerance of 59.62°. The [wrist reset](../scripts/reset_lift_wrist.py) used the course reset loop on joint 4 alone while the forearm rested on a support. The [wrist log](../output/mt01-wrist/manual-check/wrist-reset-d23zbP) stopped on the voltage or temperature check for the gripper. The original message did not record which value triggered it. Later reports include both values. The [supported startup check](../output/mt01-wrist/manual-check/hold-check-ZufvRB) subsequently measured 2,733 ticks at wrist bend, or 61.01°. It recorded zero change in all six joints across 37 hold samples and 16 post-release samples at that supported pose.

In the [16:49 first-target test](../output/mt01-wrist/manual-check/mt01-step-CRPuGf), the [local runner](../scripts/test_live_lift.py) used the course policy adapter and sent its full first position target. The preflight voltage was 11.9–12.1 V and the highest reported temperature was 29 °C. Both cameras saw red. Starting ticks were `[2059, 1125, 2868, 2733, 2092, 2361]` and the target was `[2058, 1122, 2844, 2753, 2095, 2495]`. The elbow goal read back as 2844 while the measured position stayed at 2868 across 28 samples spanning 445 ms. Wrist bend advanced 18 ticks and the jaw advanced 20. The no-progress check stopped the move and the hold routine released torque. There is no post-release trajectory for this attempt.

The 24-tick upward request (2.11°) was larger than the previous seven-tick request. Neither produced measurable upward motion at the tested limits. The cause remains open. This test captured neither delivered effort nor motor current. The earlier gravity-assisted movement does not establish a minimum command size that works under load.

### Whole-arm Lift reset

The [16:51 start](../output/mt01-wrist/manual-check/mt01-step-5d5biZ) differs from the earlier supported start. Its shoulder and elbow were outside the course start window. The [Lift home file](../configs/lift_home_right.json) stores the course reference and a higher endpoint for the home follower. The table gives angles in degrees and jaw opening in percent. Encoder conversions use this arm's installed calibration.

| Joint | Saved at 16:51 | Course reference | Staged target | Staged ticks |
|---|---:|---:|---:|---:|
| Base rotation | −8.13 | 8.16 | 8.16 | 2244 |
| Shoulder | −59.34 | −89.46 | −91.96 | 1019 |
| Elbow | 75.12 | 88.48 | 85.98 | 2848 |
| Wrist bend | 62.51 | 71.62 | 69.12 | 2825 |
| Wrist roll | 3.82 | 7.98 | 7.98 | 2138 |
| Jaw opening | 24.13 | 22.41 | 22.41 | 2357 |

The [reset rehearsal](../scripts/lift_home.py) checks the course values and both endpoints against the saved calibration. The stock Reset reached its strict tolerance on the course virtual follower in 32 commands. The [geometry check](../scripts/lift_reset_path.py) found possible table contact partway through it. The staged rehearsal starts from the saved 16:51 sample. It changes the shoulder angle by −10° first, then interpolates all six values together with the course step limits. The shoulder, elbow and wrist bend finish 2.5° below the nominal values to improve jaw clearance. The quantized endpoint passes all six strict ±3° or ±3 percentage point limits.

| Predicted lowest jaw point relative to table | Stock minimum | Staged minimum | Staged endpoint |
|---|---:|---:|---:|
| Console angles | −18.24 mm | 4.48 mm | 9.83 mm |
| Fitted angles | −3.23 mm | 21.83 mm | 34.10 mm |

These are kinematic estimates from both jaw meshes sampled at intervals of at most 0.25° or 0.25 percentage point. They omit the support, cable, other obstacles, real tracking error and dynamics. The two estimates disagree on absolute height. Neither certifies physical clearance. No powered reset was attempted. The elbow response and the risk of dropping the forearm on release remain unresolved.

[Lift Home.command](../Lift%20Home.command) reads the six encoders and checks torque state. The [saved preview](../output/mt01-wrist/lift-home.png) works with motor power off. The live display shows the staged target by default. C switches between the staged and course targets. The colors always show the strict course tolerance and the separate start count uses the wider course window. Neither the guide nor the rehearsal sends motor commands. The existing physical first-step button still requires the earlier verified supported pose.

### Synchronized Lift replays

**Correction.** An earlier run reported three grasps and one lift. It captured the wrist before refreshing the scene for the front camera. Discard those results. The [corrected replay](../scripts/replay_course_lift.py) refreshes both views at the same simulation step. All nine trials timed out at 390 steps (13 seconds) without a grasp. The supported and nominal trials also gave the same results with the video recorder disabled.

| Initial pose | Depths from chair edge | Grasps | Lifts | Center replay |
|---|---|---:|---:|---|
| Supported at 16:49 | 247, 250, 253 mm | 0/3 | 0/3 | [Simulation](../output/mt01-wrist/supported-start/lift-250.mp4) |
| Nominal course | 247, 250, 253 mm | 0/3 | 0/3 | [Simulation](../output/mt01-wrist/course-home/lift-250.mp4) |
| Staged | 247, 250, 253 mm | 0/3 | 0/3 | [Simulation](../output/mt01-wrist/staged-home/lift-250.mp4) |

Each replay initializes the simulator at the specified pose, lets the joints settle and runs MT-01 using the fitted home wrist view, console angles and course adapter. Red is 2 mm left of center. The physical support and actual servo response are omitted. These are policy tests starting at the endpoints. They do not execute the reset trajectory.

Run the staged rehearsal and policy simulations offline from the project root. The optional `--stock` mode of `scripts.lift_home` uses the course simulator and also requires PyAV.

```sh
.venv/bin/python -m scripts.lift_home --simulate
export PYTHONPATH="$PWD/src:$PWD"
scripts/h0/.venv/bin/python -m scripts.replay_course_lift
scripts/h0/.venv/bin/python -m scripts.replay_course_lift --course-home
scripts/h0/.venv/bin/python -m scripts.replay_course_lift --staged-home
```

### Automatic Reset followed by continuous Lift

The [16:57 sample](../output/mt01-wrist/manual-check/mt01-step-yDk3y7) came from a manual adjustment. Three fresh reads and the subsequent live camera check agreed on `[2242, 1063, 2865, 2849, 2139, 2380]`. All six axes met the **strict** course reset limits. The earlier “Rest changed since hold” message came from the separate one-step test tied to the 16:49 supported pose. That test now distinguishes its own pose restriction from the course readiness check.

The read-only course check saw red on target and in the wrist view in 5/5 pairs, with a maximum 16.2 ms receipt difference. Torque was off. The retained goals were `[2058, 1122, 2844, 2753, 2095, 2495]`. The base goal differed by −184 ticks (−16.18°). The new policy prediction requested −2.31° at the elbow. No physical commands were issued. The earlier elbow stall and forearm drop remain unresolved. Neither meeting the start limits nor passing inference demonstrates upward elbow response or safe support when torque is released.

The [simulation runner](../scripts/auto_lift_sim.py) calls the package's `execute("home", "lift")` and `execute("run", "lift")` in one scene. Reset drives the simulated joints, then the continuous course loop receives the resulting state and both rendered images. The environment ends an episode on success, fall or 390 policy steps. The course's [Lift loop](../guidance/track1_robot_console/scripts/lift_loop.py) itself runs until interrupted. The simulated bus does not emulate firmware settings or the observed stall.

For the fitted comparison, the policy receives console joint values plus the fitted angle differences. Its targets are mapped back by subtracting those differences. The gripper percentage is unchanged. The simulation also uses that fit to place the arm. This tests consistency with the assumed geometry and gives no independent measurement of the actual offsets.

| Start and policy convention | Cube depth | Reset steps | First close | Simulated outcome |
|---|---:|---:|---:|---|
| 16:57, console | 250 mm | 0 | None | [Timeout, 0 mm](../output/mt01-wrist/auto-lift/latest/result.json) |
| 16:57, fitted | 247 mm | 0 | 220 | [Lift, 50.30 mm](../output/mt01-wrist/auto-lift/fitted-near/result.json) |
| 16:57, fitted | 250 mm | 0 | 160 | [Lift, 50.65 mm](../output/mt01-wrist/auto-lift/fitted/result.json) |
| 16:57, fitted | 253 mm | 0 | 155 | [Lift, 50.01 mm](../output/mt01-wrist/auto-lift/fitted-far/result.json) |
| 16:51, console | 250 mm | 77 | None | [Timeout, 0 mm](../output/mt01-wrist/auto-lift/displaced/result.json) |
| 16:51, fitted | 250 mm | 77 | None | [Timeout, 0 mm](../output/mt01-wrist/auto-lift/reset-fitted/result.json) |
| 16:51, fitted, settle at 16:57 reference | 250 mm | 93 | 210 | [Lift, 51.18 mm](../output/mt01-wrist/auto-lift/return-and-lift/result.json) |

[Simulate Reset and Lift.command](../Simulate%20Reset%20and%20Lift.command) reproduces the [last row](../output/mt01-wrist/auto-lift/return-and-lift/lift-250.mp4). It adds one simulated command to match the measured reference and 15 settling steps after stock Reset. All 93 reset steps and 226 policy steps run in one scene. No hardware interface is opened. The extra settling and target change were tested together, so their individual effects are unknown.

The 16:57 sample already satisfied the course reset conditions. The 16:51 sample required travel, and the course reached all six reset tolerances before starting Lift. Each row represents one simulated trial. Reproduce the center comparison with the following commands. Add `--out` with a new directory to save a video and JSON file.

```sh
export PYTHONPATH="$PWD/src:$PWD"
scripts/h0/.venv/bin/python -m scripts.auto_lift_sim
scripts/h0/.venv/bin/python -m scripts.auto_lift_sim --fitted
scripts/h0/.venv/bin/python -m scripts.auto_lift_sim --displaced --fitted
scripts/h0/.venv/bin/python -m scripts.auto_lift_sim --displaced --fitted --match-sample
```

### Repeat the pickup analysis offline

These commands use saved measurements, the local training data and SAPIEN. They require no camera or serial device.

```sh
export PYTHONPATH="$PWD/src:$PWD"
r=$(mktemp -d runs/pickup.XXXXXX)
sim=scripts/h0/.venv/bin/python
.venv/bin/python scripts/fit_pickup_view.py --out "$r/anchored"
"$sim" scripts/replay_pickup.py --out "$r/baseline"
"$sim" scripts/replay_pickup.py --anchored "$r/anchored" --out "$r/alternate"
"$sim" scripts/replay_pickup.py --anchored "$r/anchored" --aligned-angles --out "$r/aligned"
"$sim" scripts/replay_pickup.py --anchored "$r/anchored" --fixed-reference --out "$r/fixed"
"$sim" scripts/compare_lift_inputs.py --out "$r/lift-real-starts.csv"
```

## Offline replay

Run from the repository root. The following uses saved numbers and the local simulator. Each replay creates a new directory. The two range warnings are expected for these recordings.

```sh
o=output/mt01-wrist
d=$o/manual-check
py=.venv/bin/python
mkdir -p runs
r=$(mktemp -d runs/manual-repeat.XXXXXX)
"$py" scripts/follower_ranges.py --samples "$d/manual-01.csv" \
    --intervals "$o/manual-intervals.json" --out "$r/offline-profile.json"
for spot in center offset; do
    "$py" scripts/verify_follower_pose.py \
        --board "$d/board-home.json" "$d/board-rotated.json" \
        --samples "$d/wrist-board-01.jsonl" "$d/wrist-board-02.jsonl" \
        --profile "$r/offline-profile.json" --rest "$d/$spot.csv" \
        --out "$r/$spot-check.json" --sim-camera-out "$r/$spot-camera.json"
done
PYTHONPATH="$PWD/src" scripts/h0/.venv/bin/python scripts/mt01_wrist_home.py \
    --adapter "$o/home-corrected.safetensors" \
    --calibration "$r/center-camera.json" --trace-stack --out "$r/sim"
```
