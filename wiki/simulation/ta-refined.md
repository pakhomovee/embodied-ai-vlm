# Verified TA simulator and demonstration replays

**The verified profile passes 50 of 50 Lift, 85 of 100 Stack and 77 of 100 Sort replays.** These counts come from the original measured trajectories, recorded gripper requests and the same frozen placement estimates for every profile. All 250 simulator outcomes, including 38 misses, were checked against the regression fixture on an Apple M4 with SAPIEN 3.0.3. The archive has no official per-episode success labels.

[Fly around the simulator](interactive-review.md) with `uv run --locked python -m scripts.view_ta --task sort`. To verify the results with the recording archive, see [Run locally](#run-locally).

Use [`setup=ta_refined`](../../configs/setup/ta_refined.yaml) for the current simulator. See the [camera calibration and validation plan](camera-validation.md) for the latest comparison against the TA recordings. [`ta_fixed`](ta-fixed.md) retains the original lens remap. The default `track1`, hardware runners and MT-06 policy are unchanged.

**Stack placement improved. Sort results are mixed.** The new profile reduces image differences on all five camera streams. It also brings the simulated green cube closer to its recorded final position in Sort, but loses one net success on the 20 reserved Sort episodes.

| What the simulator reproduced | Full archive, previous → refined | Reserved episodes, previous → refined |
|---|---:|---:|
| Stack success with physical support and dwell | 64 → 85 of 100 | 11 → 18 of 20 |
| Stack success under the historical 5 mm rule | 10 → 37 of 100 | 0 → 9 of 20 |
| Stack red supported by green at the end | 76 → 91 of 100 | 15 → 18 of 20 |
| Stack median final horizontal center separation | 10.08 → 5.87 mm | 10.10 → 5.06 mm |
| Sort task success | 73 → 77 of 100 | 14 → 13 of 20 |
| Sort median green final position error, estimated | 21.1 → 14.2 mm | 30.1 → 23.8 mm |
| Sort median red final position error, estimated | 8.3 → 8.9 mm | 11.6 → 10.2 mm |
| Lift regression | 50 → 50 of 50 | — |

These are physical replays of recorded demonstrations. The five measured arm joints drive the simulator with finite stiffness, velocity targets and gravity. The jaws receive recorded requests. The cubes start at the same estimated positions in each comparison and move through simulated contact. No controller predicts actions during this test. The results cannot establish closed-loop policy success or hardware performance.

## What changed

### Lift

Both profiles use the same physics. Lift and Lift Hold now share a [right wrist camera fit](../../configs/ta_session/ta_refined_lift.yaml) with depth-dependent focus. The [Lift replay](tasks/lift.md) requires an opposing grasp with the cube underside at least 50 mm above the table. The separate Lift Hold benchmark also requires three seconds of stable support. This report scores the height crossing.

### Stack

The [current scorer](tasks/stack.md) follows [Stanley’s implementation](https://github.com/pakhomovee/embodied-ai-vlm/blob/888a77f74f8f17d6348ad1500aa9b56198a8dc0f/src/so101/simulator/stack_env.py#L49-L68). A prior grasp, release, upper-face support, table support and 120 consecutive stable physics ticks are required. The 5 mm number describes initial clearance and an independent centering diagnostic. Changing the scoring rule left the recorded simulation paths identical for both profiles. The 48 additional refined passes reflect scoring alone. Comparing both profiles under the same physical rule shows 21 additional passes from the earlier calibration work.

The previous model already grasped red in 98 of 100 replays. The main error accumulated in transfer and release. On reserved episodes, the median wrist flexion discrepancy during the loaded part of the transfer was −3.16°. Where red ended supported by green, its center was a median 6.48 mm too far forward relative to green.

The [Stack fit](../../configs/ta_session/ta_refined_stack.yaml) changes the simulated right base by (−3, −1, +2) mm in table coordinates, raises arm stiffness from 80 to 210 and damping from 8 to 9, and adjusts the right jaw percentage at its existing mechanical stop from 18.40 to 17.80. The gripper force and gains are unchanged. The reserved median wrist discrepancy fell to −1.38° and the median forward offset on supported placements fell to 0.82 mm. Grasp count stayed at 98 of 100.

In episode 13 the final center separation fell from 7.61 to 3.10 mm. Both profiles pass. In episode 38 it fell from 27.38 to 9.59 mm. Only the refined simulator achieved continuous stable support.

The 15 remaining refined misses fall into four groups. The classifications below use simulated contact histories. The recording ends for 19 and 63 were also checked in the top and wrist views.

| Episodes | What happened |
|---|---|
| 19, 63 | No qualifying red grasp. Clip 19 ends with separate cubes. In 63 green is on red, the opposite order. |
| 15, 42, 57, 64, 79, 83, 96 | Red was grasped and briefly supported. It ended back on the table. |
| 2, 91 | Support occurred but the simulator never detected a full release while supported. Episode 2 ended just 0.52 mm off center. |
| 40, 55, 80, 95 | Red ended supported and released, but the uninterrupted stable period was too short. |

As a separate timing check, holding the final command for 16 more control frames (0.53 s) allowed 40, 80 and 95 to complete the dwell. Episode 55 remained unstable. These extensions are excluded from the reported scores and stored outcomes. Neither the timing experiment nor the scoring change affected the camera images.

### Sort

In 20 of the 27 baseline misses, green failed at least one final placement condition. The left arm sometimes displaces it before the fingers pinch. The [Sort fit](../../configs/ta_session/ta_refined_sort.yaml) moves the simulated left base 5 mm forward and adjusts pan by +0.8°, wrist flexion by −1° and roll by +5°. Smaller pose offsets apply to the right arm. Both front-camera sessions use this same arm fit, with the original drive settings and gripper calibration.

On the reserved episodes the earlier front view went from 7 to 5 passes out of 10 and the later view from 7 to 8 out of 10. The recordings were made in different sessions, so that comparison alone cannot isolate a camera effect. The replay uses joint data and never steers from camera pixels.

* **Episode 63** gained a grasp. Five frames before the recorded green grasp, the green cube had shifted about 10 mm in the previous replay and less than 1 mm in the refined one.
* **Episodes 23 and 28** lost the left grasp. The green cube never cleared the table by even 0.1 mm. In 28 it had already moved about 24 mm five frames before the recorded grasp. Both simulations transferred the red cube.

The [Sort rule](tasks/sort.md#reset-actions-and-scoring) requires both cubes wholly inside their intended zones, released, supported and stable for 0.5 s. Transport history is reported separately. Episode 98 passes that rule. Its earlier classification as a miss accounts for the change from 76 to 77 without changing motion. A fresh simulation has a 45-second budget, but a replay ends when the recorded motion ends. The check never adds time to complete a dwell.

| Main issue in the 23 refined misses | Episodes |
|---|---|
| Green never rose 5 mm in the sampled trajectory | 2, 4, 8, 9, 23, 28, 32, 49, 64, 65, 67 |
| Red never rose 5 mm | 72, 73, 91, 97 |
| Both placements qualified but the clip ended before the dwell completed | 12, 13, 33, 71 |
| A cube extended across the zone boundary | 27, 54, 78 |
| The 23-frame recording ended before pickup | 29 |

A contact can register a grasp even if the cube never clears the table. The 5 mm height above is a diagnostic for missed lifts. It does not enter Sort scoring. The reported profile uses the original cube poses, jaw meshes and arm calibration in the linked configuration. No per-episode perturbations or experimental fingertip changes were used.

For Sort, the position metric compares the final simulated cube center with the last top-view color contour projected onto a plane 15 mm above the table. The plane approximates the center of a resting 30 mm cube. Occlusion, perspective, tape geometry and rolling introduce uncertainty. A smaller median position error can coexist with more missed pickups.

### Cameras

The table below records the earlier `ta_fixed` to `ta_refined` comparison at `4e98215`. For the subsequent 300 px edge correction, updated wrist fits, Lift focus and measurements for all three tasks, use [Camera validation](camera-validation.md).

The previous blur filter only affected surfaces within 65 mm of the optical center. Relocating the lens left much of the near workspace outside that range. The new [camera response](../../configs/ta_session/optics.yaml) blends near and distant blur with inverse depth between 115 and 260 mm. A fixed RGB transform per stream approximates the recorded exposure and color. The model also renders a small board behind the lens, without adding collisions. The front poses stay fixed. Wrist focal lengths and mounting transforms were fitted separately to the observed cube silhouettes before and during grasps.

| Reserved camera stream | Sampled frames | Mean absolute channel error, previous → refined | Median visible cube center error, previous → refined |
|---|---:|---:|---:|
| Stack top | 140 | 26.45 → 20.31 | Red 7.3 → 5.9 px |
| Stack right wrist | 140 | 50.86 → 45.33 | Red 21.3 → 19.1 px |
| Sort top | 240 | 31.73 → 23.44 | Green 3.0 → 3.0 px |
| Sort left wrist | 240 | 55.84 → 39.26 | Green 78.8 → 69.4 px |
| Sort right wrist | 240 | 52.31 → 49.88 | Red 41.8 → 42.2 px |

Pixel error uses all evaluated frames at 80 × 60 resolution on a 0–255 scale. It includes the tabletop and responds to lighting. Center errors use native 640 × 480 images and only frames with a color detection in the recording and both renders. The respective matched counts are 109, 127, 206, 83 and 205. The left wrist often sees only a partial cube. The right wrist's red center error is slightly worse on the reserved sample. These residuals matter even when the average image looks closer. Cube markings, cables, shadows and automatic exposure can still differ visibly.

## Data and validation

The archive contains 100 Stack and 100 Sort episodes with 24,883 and 33,526 synchronized time points respectively. We decoded every fifth frame plus the final three frames of each episode for color tracking, covering 5,257 and 6,982 time points. We compared rendered views at 694 Stack and 1,190 Sort time points, for 4,958 camera frame comparisons per profile.

Frame selection includes the first and last frame, approach, grasp, mid-transfer, pre-release and post-release for each available arm. The approximate carrying interval is the longest stretch of at least ten frames within 1.05 percentage points of 31% right or 27.8% left jaw opening. The samples are 18 frames before and two frames after its start, the midpoint, six frames before its end and eight frames after. We omit unavailable and duplicate frames.

The [per-episode measurements](../../experiments/records/ta-refined-metrics.csv) include both profiles. Weight each camera's mean absolute error by `sampled_frames_per_camera` to reproduce the frame averages. Empty fields denote inapplicable or unobserved values. Task success is recorded at the first qualifying tick, while final placement is evaluated at the end of the clip.

For each task we used 80 episodes to tune a single set of parameters, reserving episodes 3, 8, …, 98 for this comparison. The previous calibration had already used this archive, so this is an internal validation split. Candidate fits were compared on transfer error, placement and replay outcomes. The fits describe effective simulator parameters. They do not uniquely identify mechanical joint zeros or physical camera mounting dimensions. Do not copy them onto a robot.

## Run locally

From the project root, with the TA LeRobot v3 data under `dataset/lerobot-v3/real`, use the saved [episode inputs and outcomes](../../experiments/records/ta-refined-replays.csv).

```sh
uv run --locked --extra lerobot-data python -m scripts.replay_ta_fixed --setup ta_fixed --archive
uv run --locked --extra lerobot-data python -m scripts.replay_ta_fixed --setup ta_refined --held-out
uv run --locked --extra lerobot-data python -m scripts.replay_ta_fixed --setup ta_refined --archive
```

Use the [original LeRobot v3 release](../data/README.md#ta-replay-inputs), including the Parquet files for Lift, Stack and Sort. The replay command checks outcomes against the fixture, including known misses. Contact-sensitive outcomes can vary with platform or physics version. A mismatch lists the task and episode for inspection. `--archive` runs all 250 episodes. `--suite` retains the previous 52-case selection. With neither flag the command checks Lift 0, Stack 13, Sort 43 and Sort 68. Replays use the stored initial top-view estimates, so they require joint data but no video decoder.

For a rendered scene, call `compose_run("stack_env", ["setup=ta_refined"])` or `compose_run("sort_env", ["setup=ta_refined"])`. For Sort episodes 0–48 include `"setup.front_view=sort_A"` in the overrides. The default Sort view is B, used from episode 49 onward.
