# Station geometry and camera audit

[Full-frame top and wrist rendering results](sensor-render.md)

[Compare the synchronized recordings and renders](station-views.html) · [Inspect the wrist board](../../runs/walkthroughs/station_8490/pcb.png) · [Reconstruction method](walkthrough-reconstruction.md)

**The camera images are distinguishable.** The top view gives useful placement cues near the center. The largest error is the left wrist during Sort. A rigid camera in the simulator can still be in the wrong physical location. Use this model for replay diagnostics and visual review. Millimetre placement, matching sensor settings and transfer of a trained controller remain unverified.

The results below describe the original tape-based top poses. See the [policy camera update](policy-cameras.md) for the current cube-aligned top views and the wrist trial.

## What changed

Both articulated walkthrough profiles now use the supplied 1280 × 1707 close-up. The [mesh generator](../../scripts/map_wrist_reference.py) maps the roughly 300-pixel board region onto a subdivided 32 mm square. The corner covered by a red lead borrows the opposite mounting hole. The four leads and plug are separate geometry, so the cable moves with the gripper. The 96 × 96 walkthrough crops remain historical evidence. The new image is a shared appearance reference, with lighting baked into it. It provides no physical scale. Lift also shows this hardware. Existing scans, archived videos, home configurations and the contact model are unchanged.

Use `--fixed-wrists` to hold each side's Sort translation, rotation and focal length constant across tasks. Focus, color, joint offsets and the top view still follow the task. The normal replay uses the existing effective fits to preserve comparability. Sort A and B already share both wrist transforms. Left and right have separate mounts.

```sh
.venv/bin/python -m scripts.view_ta --setup station_8490 --task lift --episode 0 --fixed-wrists
```

## Dimensions in the phone recordings

Both original movies matched their [SHA-256 manifest](../../configs/reconstruction/walkthroughs.json). The checks use upright phone frames, the existing sparse camera solution and the independent dense reconstruction aligned to it. The station scale was set from nominal tape landmarks. These measurements test the consistency of shapes and spacing within that scale. They cannot detect a common scale error. The two physical stations have no established correspondence to the two Sort sessions.

All distances below are millimetres. Directions are from the follower bases. Depth runs away from the bases. The near offset is relative to the registered origin, with no second measurement of the table edge.

| Quantity | Simulator | IMG_8490 | IMG_8491 |
|---|---:|---:|---:|
| Near edge of first crossbar | 150 | 148.4 | 148.8 |
| Far edge of last crossbar | 350 | 350.3 | 345.8 |
| Clear depth | 164 | 169.0 | 163.4 |
| Clear width, right | 166 | 171.0 | 164.0 |
| Clear width, middle | 156 | 160.3 | 159.8 |
| Clear width, left | 166 | ~159¹ | 179.3 |
| Tape width, range of strip medians | 18 | 16.5–17.0 | 15.0–17.0 |
| Red cube, two spans and height | 30 × 30 × 30 | 35.7 × 31.0 × 30.0 | 34.2 × 31.2 × 28.1 |
| Green cube, two spans and height | 30 × 30 × 30 | 32.4 × 27.8 × 28.6 | 29.4 × 27.9 × 27.9 |
| Right wrist board edges | 32 | 24.9–29.8 | 25.0–29.8 |
| Right board center height | fitted separately | 107.9 | 108.8 |

¹ No registered 8490 view supplied a reliable two-edge measurement of the leftmost rail. Frame 514 at 17.13 s gives 176.8 mm center spacing from the aspect ratio of the undistorted quadrilateral, assuming a 182 mm crossbar pitch. Subtracting nominal 18 mm tape gives 158.8 mm clear. Other single-view estimates differ from multi-view spacing by up to tens of millimetres. This fallback has low confidence.

The [measurement script](../../scripts/measure_walkthrough_geometry.py) samples intensity across each projected strip in 0.5 mm increments, rejects clipped or ambiguous profiles, and takes medians first per view and then across views. For 8490, the near/far crossbars and rails right to left had 44/11 and 4/19/6/0 usable views. For 8491 they had 80/88 and 28/69/50/13. The 8491 leftmost center ranges from 575 to 586 mm between the 10th and 90th percentiles. The apparent 13 mm excess in clear width needs a direct check. Nominal tape geometry remains in place. The atlas and task boundaries depend on the same layout.

Cube dimensions bound reconstructed pigment in fitted face axes. Heights use the 95th percentile above a local ring of tabletop samples. On 8491 the nearby table surface itself lies 7–11 mm above the global plane. Edge blur, missing surfaces and scan drift explain why these values cannot be used as precision collider dimensions.

### Arm and camera hardware

Each row uses the static pose fitted to that walkthrough. The height numbers are 99th percentiles of sampled surfaces in a cropped region. Sparse coverage can remove the highest part of the arm. The scale trial rescales CAD samples around the fitted root without refitting the joints. It compares distances to the nearest scan surface. It gives a sensitivity check on the fitting data.

| Station and arm | Root x, y | CAD / scan height | Median error at 100% | Best tested scale / error |
|---|---:|---:|---:|---:|
| 8490 left | 37.7, 488.5 | 172 / 165 | 5.4 | 100% / 5.4 |
| 8490 right | 29.7, 125.4 | 199 / 159 | 9.7 | 95% / 8.4 |
| 8491 left | 22.7, 479.0 | 173 / 162 | 8.3 | 95% / 7.9 |
| 8491 right | 19.2, 123.9 | 197 / 178 | 9.3 | 90% / 8.3 |

The best right-arm score on 8491 is at the lower end of the search. There is no consistent scale correction across all arms. The stationary root separations are about 363 and 355 mm laterally, compared with 362 mm nominal. The root height of 2.4 mm seats the CAD shell by construction. The observed board edges also disagree with the nominal square. I kept the original CAD dimensions. The original held-out phone checks missed their 5.4 px median target for both tape (7.0 / 12.9 px) and board (10.0 / 8.8 px).

On 8490 the rear swivel triangulates at about 478 mm above the table from frames 380–398 (12.67–13.27 s), with 3.4–5.3 px reprojection errors. The model puts its ball 41 mm above the lens, or about 423 mm in replay. This discrepancy is unresolved. On 8491 two rear housing details measure about 416 and 441 mm in frames 572 and 579 (19.07 and 19.30 s). Their separation is about 43 mm. These are different landmarks from the 8490 swivel. The actual optical center is hidden. The nominal 407 mm lens height and approximately 382 mm demo fit remain distinct. The top shell (34 × 79 mm main piece), boom, clamp, wrist barrel and cables are estimates.

The 600 mm depth, 600 mm working width, additional 582 mm beyond the divider, 20 mm tabletop thickness, 110 mm mount footprint and 64 mm side margin still lack independent end-to-end checks. The scan omits portions of the edges and underside. The [8490 measurements](../../runs/walkthroughs/station_8490/dimensions.json) and [8491 measurements](../../runs/walkthroughs/station_8491/dimensions.json) retain the per-strip counts and scale sweep.

## Camera geometry

The renderer and decoded streams use 640 × 480 at 30 recorded ticks per second. Simulation advances eight 240 Hz steps between ticks. The table gives angles between the outermost pixel centers on the central row and column of the final image. The distorted top view has no single uniform angular scale.

| Stream | Horizontal × vertical | Focal length in pixels | Optical center in mm |
|---|---:|---:|---|
| Top, Lift and Stack | 73.61° × 51.69° | 570.22 / 570.18 | 253.56 near, 280.68 from left, 381.78 high |
| Top, Sort A | same | same | 263.63 near, 295.64 from left, 382.11 high |
| Top, Sort B | same | same | 257.93 near, 296.52 from left, 382.34 high |
| Right wrist, Lift | 29.72° × 22.50° | 1204.16 | (3.54, 64.16, −6.93) |
| Right wrist, Stack | 29.95° × 22.67° | 1194.58 | (2.20, 67.94, −9.82) |
| Right wrist, Sort A and B | 29.44° × 22.29° | 1215.96 | (4.05, 66.68, −9.08) |
| Left wrist, Sort A and B | 31.44° × 23.83° | 1135.00 | (7.51, 66.61, −6.72) |

Wrist coordinates use each gripper link's local axes. The right optical center varies by up to 4.94 mm between task fits. The simulator holds the camera rigid relative to its gripper at sampled poses in Lift 0, Stack 13 and Sort 43/68, within 0.001 mm numerical tolerance. This tests attachment only. In Sort the fitted left center lies about 5 mm off the visual barrel axis. The lens pose and decorative hardware were fitted separately. The close-up shows the back of the PCB, so it cannot locate the entrance pupil.

The top camera uses the supplied [OpenCV calibration](../../guidance/track1_details/track1_reference_scripts/scripts/distort.py), with principal point (327.46, 260.84). Beyond 300 px radius the simulator extrapolates because the supplied polynomial folds. About 18% of pixels use this continuation. No final remap sample fell outside the source buffer. The intermediate render's 117° horizontal angle is not the final sensor angle. The wrist uses centered (320, 240) square-pixel pinholes without a measured distortion map. [8490 runtime settings](../../runs/walkthroughs/station_8490/optics.json) · [8491 runtime settings](../../runs/walkthroughs/station_8491/optics.json)

### Changing the optics at a fixed replay tick

The following values are mean absolute 8-bit channel errors after reducing both images to 80 × 60. Lower values are closer. The trial changes focal length while holding pose, scene, color and focus constant. The last column uses the 50° vertical angle from the course [example](../../guidance/track1_details/track1_reference_scripts/scripts/robot.py). That value is an example setting, with no supplied per-unit wrist calibration. The table shows 8490, and 8491 had the same ordering of winners.

| Demo and wrist | Fitted | 10% shorter | 10% longer | Course 50° |
|---|---:|---:|---:|---:|
| Lift 0 right | **32.08** | 33.33 | 32.16 | 52.74 |
| Stack 13 right | **34.29** | 37.48 | 34.87 | 68.41 |
| Sort 43 right | **38.53** | 39.52 | 39.39 | 55.61 |
| Sort 43 left | **36.15** | 38.13 | 36.57 | 59.20 |
| Sort 68 right | 37.18 | **35.61** | 38.62 | 59.88 |
| Sort 68 left | 28.31 | 31.13 | **27.98** | 53.31 |

A second trial copied the full right Sort pose and focal length into Lift and Stack. On 8490, Lift 0 worsened from 32.08 to 33.45 and Stack 13 improved from 34.29 to 33.83. On 8491 the changes were 32.37 to 33.73 and 33.49 to 32.90. A shared physical mount is plausible. Object pose, jaw compliance, joint offsets, exposure and lens calibration all influence these scores. Image error alone cannot identify a unique wrist transform. There is no evidence for making corrections on individual episodes.

## Demo validation

The camera verifier compares the original 30 Hz archive to the simulation at reset, near jaw closure, during carry, near release and at the end. It decodes native 640 × 480 frames and checks the frame index. The earlier fit reserved IDs congruent to 3 modulo 5. This gives 10 Lift, 20 Stack and 20 Sort episodes for internal comparisons. Prior studies have looked at this split. New footage is necessary to test generalization.

The two stations each had 600 attempted tape scanlines at reset. Interior rails gave 294 usable pairs out of 300, with a median center error of 1.25 px and a 90th percentile of 3 px. The median absolute width error was 2 px. Outer rails gave only 30 pairs out of 300. Their median center error was 4.13 px and the 90th percentile was 6.25 px. Median width difference was zero within that small visible subset. Both stations missed the 3 px outer alignment goal. Moving the top camera to align a single edge could harm the interior fit.

Both profiles completed 250 recordings each. Each produced 5,550 unique image pairs with the same task, episode, timestamp and camera keys as the archive benchmark. The table covers the 1,120 reserved pairs per profile. It tracks the visible red patch on top and right views, and green on the left wrist. Stack 63 targets green, so the red-only wrist measurement excludes that episode. The sharpness ratio uses median gradient strength in the simulation divided by that in the recording. A value of 1 indicates equal strength.

Values separated by a slash are for 8490 and 8491 respectively. The detection counts were identical across profiles. One-sided detections indicate visibility or segmentation disagreement. Both-missing cases contribute no positional information.

| Stream | Paired detections / eligible | One-sided | Median center error (px) | P90 (px) | Sharpness ratio |
|---|---:|---:|---:|---:|---:|
| Lift · top | 53 / 60 | 5 | 15.1 / 15.2 | 27.8 / 27.9 | 0.70 / 0.67 |
| Lift · right wrist | 56 / 60 | 1 | 16.4 / 15.5 | 27.6 / 26.7 | 0.77 / 0.81 |
| Stack · top | 112 / 140 | 11 | 5.9 / 5.8 | 13.8 / 13.8 | 0.64 / 0.62 |
| Stack · right wrist | 124 / 133 | 1 | 20.2 / 19.5 | 53.1 / 54.0 | 0.78 / 0.79 |
| Sort A · top | 98 / 120 | 9 | 9.9 / 9.8 | 32.2 / 32.0 | 0.66 / 0.64 |
| Sort A · left wrist | 41 / 120 | 16 | 86.4 / 86.1 | 198.9 / 198.0 | 0.78 / 0.77 |
| Sort A · right wrist | 107 / 120 | 2 | 36.4 / 36.3 | 110.0 / 110.1 | 0.77 / 0.79 |
| Sort B · top | 109 / 120 | 5 | 9.6 / 9.6 | 29.5 / 29.5 | 0.67 / 0.65 |
| Sort B · left wrist | 48 / 120 | 12 | 70.6 / 70.1 | 164.3 / 165.0 | 1.10 / 1.07 |
| Sort B · right wrist | 98 / 120 | 9 | 34.1 / 34.0 | 69.1 / 68.7 | 0.71 / 0.73 |

Two frames after the jaw signal reaches its plateau, the left wrist green center misses by a median **66.4 / 66.6 px in Sort A** and **51.1 / 51.2 px in Sort B**, with ten paired detections per session and profile. Corresponding right wrist errors are 23.8 / 23.8 and 25.6 / 25.6 px. The left reset jaw edge differs by 9 px in A and 11 px in B on both profiles. These discrepancies persist even before carrying a cube. The cube measurements combine projection, pose, physics and segmentation errors. They cannot be attributed entirely to a misplaced lens.

## What still needs work

1. **Physical camera calibration.** Record a known-size target across the full sensor at operating resolution, crop and focus, including oblique angles and corners. Fit each unit's focal lengths, principal point and distortion. Check residuals at held-out poses. Record device identity, orientation, focus, exposure, gain, white balance, frame rate and any digital zoom. The archive establishes output dimensions and cadence. It does not expose a complete hardware control state.
2. **Hand–eye alignment and top placement.** Capture synchronized joint readings and fixed board observations through varied rotations and depths on each arm. Estimate a single rigid transform per physical wrist and test on unseen poses. Register the top camera independently to surveyed table points for each physical station. Measure the actual bracket, PCB, lens axis, boom hinges and lens height. Resolve the 8490 swivel discrepancy and left wrist barrel offset. The camera fits here are unsuitable as hardware installation instructions.
3. **Independent metric survey.** Place a ruler or calibrated target on the plane and a vertical reference beside the arms. Survey table edges, tape boundaries, base screw centers, link axis distances and cube side lengths. Recheck the outer rails and gripper heights from multiple sides. Rebuild the table atlas, collision layout and scoring zones together if the dimensions change. The phone model shares the handout scale.
4. **Contact and drive physics.** The simulator already steps gravity, rigid bodies, joints, drives, friction and grasp contacts. Replay success does not establish physical fidelity. Measure object mass and inertia, jaw force versus opening, pad compression, edge bevel, static and sliding friction, rolling or torsional resistance, bounce and slip under load. Identify servo lag, deadband, backlash, saturation, gravity sag and joint compliance. Validate measured forces, contact onset, lift height, release and settling against unseen grasps. Tape has no raised collision edge. The camera, clamp and cables lack measured inertia and cable forces.
5. **Appearance and timing.** Current RGB transforms, lights and inverse-depth blur are approximations. The boom casts a conspicuous synthetic shadow. Dynamic exposure, rolling shutter, motion blur, noise, lens shading, material reflections, cable flex and compression remain incomplete. Measure frame-to-encoder delay, cross-camera skew and jitter. A matching frame index alone does not demonstrate simultaneous capture.
6. **Closed-loop transfer.** The replays start from archived pose estimates and follow prerecorded commands. Cube center and area errors include occlusion, missed grasps and pose drift. Test fresh placements, perturbations, occlusions, failed grasps, retries and different lighting with the actual policy in the loop. Compare with supervised physical trials before using simulated success as a real success estimate.

## Reproduce

From the repository root, use the project environment with LeRobot data dependencies, the local archive, SAPIEN graphics support and the registered walkthrough files under `runs/walkthroughs`. The geometry check also needs COLMAP. The camera checks do not drive a robot. Run the viewer comparison after generating its image sheets.

```sh
.venv/bin/python -m scripts.map_wrist_reference
.venv/bin/python -m scripts.measure_walkthrough_geometry
.venv/bin/python -m scripts.check_station_views --archive-top
.venv/bin/python -m scripts.check_station_views
for station in station_8490 station_8491; do
  out="runs/walkthroughs/$station"
  .venv/bin/python -m scripts.verify_walkthrough_replays "$station" --archive-top --out "$out/camera-replay"
  .venv/bin/python -m scripts.measure_station_materials "$station" --archive-top --output "$out/camera-replay/final-tape.csv"
  .venv/bin/python -m scripts.report_station_views "$out/camera-replay/metrics.csv"
done
```

[8490 camera summary](../../runs/walkthroughs/station_8490/camera-replay/view-summary.json) · [8491 camera summary](../../runs/walkthroughs/station_8491/camera-replay/view-summary.json)
