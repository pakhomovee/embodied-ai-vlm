# Why the TA demonstration replays missed

The largest reproducible error is the mapping from recorded joint readings to the fingers' position relative to the table. The previous wrist fit also matched nearby finger corners while projecting the distant workspace incorrectly. In the paired tests, changing only the simulated arm geometry restored Lift without moving the initial cube or editing any grip request.

[Three-way Lift 0 video](../runs/console-v2/ta-alignment/lift-comparison.mp4) · [Trial parameters](records/ta-replay-calibration.json) · [Per-episode results](records/ta-replay-validation.csv) · [Replay script](../scripts/check_ta_replay_alignment.py)

## What changed in the experiment

The [TA conversion](../src/so101/actuator/ta.py) recovers degrees **relative to each recorded range midpoint**. Reproducing the encoder grid establishes the scale. It leaves the zero with respect to the URDF axes and the pose of the robot base relative to the tape uncertain. The wrist camera moves with the arm, so this error also moves the cube across the wrist image.

The trial applies constant angle corrections after the degree conversion, then translates each simulated base in table coordinates. Positive X points away from the followers, positive Y toward the left arm, positive Z up. The jaw mapping is unchanged.

| Follower | Pan | Shoulder lift | Elbow flex | Wrist flex | Wrist roll | Root translation XYZ, mm |
|---|---:|---:|---:|---:|---:|---|
| Right | −1.51° | +1.93° | −10.91° | −2.37° | +0.58° | −12.03, −1.25, −0.43 |
| Left | −2.93° | −0.80° | −5.56° | +0.23° | −0.12° | −2.62, −7.95, −0.51 |

These are effective offsets for replaying this archive. Multiple combinations of mounting, link, camera and joint corrections fit similar images. In particular the right elbow correction is large and the root displacement is close to the 13 mm search bound. Neither is an independently measured physical error. Applying these numbers to a home robot or to a policy's action vector would require separate evidence.

## How the geometry was estimated

1. Use the existing [top camera poses](records/ta-front-comparison.json) fitted to the tape for Lift, Stack and the two Sort camera positions. Back-project each first-frame color centroid to a height of 15 mm. Check that estimate with a projected 30 mm cube, fitting XY and yaw to the silhouette edges in 16 directions. Across 337 candidate cube observations the median center change was 0.67 mm and the 95th percentile was 1.41 mm. Both estimates share the same top camera calibration, so this comparison cannot exclude a common bias. **All physics tests retain the previous initial positions and yaw.**
2. Select the first measured right jaw reading at or below 33.5% after opening to at least 39%. Use 30% after 35% on the left because its mechanical floor differs. This is a closure proxy. The original cube can shift before closing. Fit the pinch location near the initial cube and penalize penetration of the table. The assumed pinch center is 7.1 mm along local X, centered on local Y. The soft target for the lowest fingertip is 3 mm above the table.
3. Use cube silhouettes from the wrist at least 15 frames before closure and [finger landmarks](records/ta-wrist-landmarks.csv). Fit each side with a robust least-squares loss. The camera trial places the lens near the modeled carrier at (2, 66.3, −8) mm in gripper coordinates, compared with (0, 38.3, −68) mm previously. The center is an assumption. With that center fixed, the fitted pinhole focal lengths are 1206 px right and 1139 px left at 640 × 480, equivalent to about 22.5° and 23.8° vertical fields of view. The [TA example](../guidance/track1_details/track1_reference_scripts/scripts/robot.py) uses 50°. A different center gives a different focal length. These values reproduce framing and do not establish the physical lens specification. A timing term was allowed in fitting. The tested render and replays use the original timestamps.
4. Reserve Stack, Lift 0 and episode IDs with remainder 3 when divided by 5 for the new fit. This gives 116 right and 73 left closure examples for fitting. The earlier fingertip-only calibration and group-level top camera calibration had already used the archive, including some of these recordings. The comparisons test transfer across demonstrations within this setup. They are exploratory and share the same camera and table assumptions.

## Independent checks on the geometry

| Median measurement | Current | Tick 2048 as zero | Fitted trial |
|---|---:|---:|---:|
| Right pinch XY distance to initial cube, 129 closures | 35.4 mm | 15.2 mm | 6.9 mm |
| Left pinch XY distance, 19 closures | 30.6 mm | 25.1 mm | 10.6 mm |
| Right lowest modeled tip relative to table | −12.2 mm | +5.1 mm | +5.4 mm |
| Left lowest modeled tip relative to table | −12.2 mm | +24.5 mm | +6.4 mm |
| Right wrist cube center error, 291 complete views from 56 episodes | 237 px | 79 px | 23 px |
| Left wrist cube center error, 20 complete views from 10 episodes | 149 px | 120 px | 31 px |

Negative height refers to placing a model directly at the recorded angles, before enforcing contacts. The physics solver resists that penetration and the arm can then miss its requested path. Nine of 129 right closures still had negative geometric clearance in the trial. The left sample is smaller. Projected center error compares the entire projected cube silhouette with the observed color contour in frames where the observed silhouette clears the image border. The same arm corrections with the old optics gave 54 px right and 49 px left. This isolates an improvement from the optical change after the arm correction.

In the actual driven Lift 0 video the red region's median center error across frames 60–100 fell from 230 to 20 px. At frame zero the dark stripe on row 240 runs from the left edge to about x=161 in the TA image, x=356–625 in the old renderer and x=25–196 in the trial. The camera changes affect the video. The physics replay receives no images.

## What the simulator reproduced

The replay interpolates the first five measured joint positions, uses their finite differences as velocity references, and holds the preceding jaw request for eight 240 Hz ticks per 30 Hz frame. Gravity, collisions, jaw limits, friction, motor gains and task scoring stay unchanged. There is no attachment, scripted cube movement or MT-06 inference. A success means the simulator's task condition was reached during the recording.

| Fixed sample | Current | Trial |
|---|---:|---:|
| Lift 0 and every fifth episode from 3 to 48 | 0/11 | 11/11 |
| Sort every fifth episode from 3 to 98 | 0/20 | 13/20 |
| Stack every fifth episode from 0 to 95 | 0/20 | 2/20 |

For Lift, using tick 2048 alone passed 8/11. Applying the trial joint offsets without its base correction also passed 8/11, with different misses. The combined correction passed all 11. The video shows Lift 0 reaching 81.95 mm bottom clearance. The [Lift test](../src/so101/simulator/lift_env.py) requires a grasp and 50 mm clearance. It has no extended hold requirement.

For Stack, 18/20 ended with red supported by green. Of those, 15 exceeded the [5 mm center tolerance](../configs/stack_env.yaml), one reached 95 of the required 120 stable ticks at the end, and two passed. Stack 13 was an additional original example outside that sample. It finished stable on green at a 6.5 mm offset. Both original Sort examples, 43 and 68, passed.

## Reproduce and decide

Run from the repository root with the archived TA files and the project's SAPIEN environment. The default runs the original four pairs. The suite compares success flags for all 132 recorded combinations. The video option uses the existing two-column Lift comparison produced by [camera_pairs](../scripts/camera_pairs.py).

```sh
PYTHONPATH=src:. scripts/h0/.venv/bin/python -m scripts.check_ta_replay_alignment
PYTHONPATH=src:. scripts/h0/.venv/bin/python -m scripts.check_ta_replay_alignment --suite
PYTHONPATH=src:. scripts/h0/.venv/bin/python -m scripts.check_ta_replay_alignment --video
```

In the CSV, baseline is the current TA simulator, tick is the 2048 comparison, seat_joints applies only the fitted angles, and seat adds the base translations. Blank success ticks mean the recorded sequence ended without meeting the task criterion. The optical changes are used only when rendering the trial.

Keep the correction in the offline replay adapter while validating absolute joint references and optical scale. The next useful measurements are independent projections of the wrist carrier and table at several depths, followed by the red and green centers at release. Retain the Stack tolerance. A separate closed-loop evaluation is needed before drawing conclusions about MT-06.
