# Camera validation against the TA recordings

See the [experimental wrist and contact replay](ta-contact.md) for the latest comparison and remaining alignment errors.

The `ta_refined` simulator uses a continuous outer lens map, independent wrist calibrations and depth-dependent focus. This comparison uses commit `4e98215` of the same profile as the baseline. The older [physical replay study](ta-refined.md) compared different profiles.

## Reproduce the checks

Use the original real LeRobot v3 archive under `dataset/lerobot-v3/real`, including the camera videos, and a working SAPIEN graphics driver. From the repository root run

```sh
uv run --locked --extra lerobot-data python -m scripts.verify_ta_cameras --examples
uv run --locked --extra lerobot-data python -m scripts.verify_ta_cameras
uv run --locked --extra lerobot-data python -m scripts.replay_ta_fixed --setup ta_refined --archive
```

The [camera verifier](../../scripts/verify_ta_cameras.py) writes `runs/ta-camera-metrics.csv`. Use `--output` to choose another file or `--task sort` to restrict the task. The audit renders all selected timestamps through the end of each recording. The first terminal result is compared with the [250 replay outcomes](../../experiments/records/ta-refined-replays.csv), even when it occurs between camera frames. The ordinary verifier and free-camera player continue to stop at the first terminal tick. No extra settling time is added.

The test covers 50 Lift, 100 Stack and 100 Sort recordings. At 30 Hz, sample both endpoints and the longest plateau of at least ten frames within 1.05 percentage points of 31% right or 27.8% left jaw opening. Use 18 frames before and two after the start, the midpoint, six before and eight after the last plateau frame. Merge duplicate timestamps across arms and skip out-of-range indices. This gives 296 Lift, 694 Stack and 1,190 Sort timestamps, or **5,550 image pairs** across all available streams. A pickup marker estimates timing from the jaw signal. It does not label success.

The old images were re-rendered at saved simulated states from the original replay. The new verifier renders directly during physics replay. Small rasterization differences are possible. The camera fit excludes episodes 3, 8, 13 and so on in each task, leaving 40 Lift and 80 per other task for fitting. The 10 + 20 + 20 reserved episodes serve as internal validation. An early left wrist fit regressed at pickup on this split and was revised. The split was also used in prior calibration work. New recording sessions would be needed for an unbiased generalization estimate.

## Changes and evidence

### Overhead lens

The supplied distortion polynomial turns back near a sensor radius of 316 px. [The simulator](../../src/so101/simulator/front.py) leaves the course inverse map unchanged up to 300 px from the calibrated principal point. Past 300 px it extrapolates along each ray using the difference between samples at 299 and 300 px. The inner 82.1% of sensor coordinates are unchanged. The wrist board can still move in a rendered top image when the wrist extrinsics change. The training label projector uses the inverse of this same map for simulated points. To isolate the original mapping, override `setup.cameras.front_edge_radius_px=null`. The unmodified `ta_fixed` and `track1` profiles retain the reference mapping.

The 640 × 480 map has zero out-of-bounds samples, zero nonpositive Jacobian determinants by finite differences and zero axis-neighbor steps over four source pixels. The [tests](../../tests/test_ta_refined.py) check these conditions, exact agreement inside the circle and round trips from the corners to within 0.02 px.

The table reports mean absolute color-channel error at native resolution on a 0–255 scale. The last column averages errors within each episode before comparing. Sort A covers episodes 0–48 and Sort B covers 49–99.

| Session | Frames | Before | After | Episodes closer |
| --- | ---: | ---: | ---: | ---: |
| All | 2180 | 25.62 | 25.01 | 250/250 |
| Lift | 296 | 28.80 | 27.85 | 50/50 |
| Stack | 694 | 22.96 | 22.31 | 100/100 |
| Sort A | 578 | 26.73 | 26.28 | 49/49 |
| Sort B | 612 | 26.05 | 25.51 | 51/51 |
| Reserved | 440 | 25.42 | 24.80 | 50/50 |

### Wrist geometry and focus

I compared simulated depth and projected image features with the recorded luminance, tape edges and colored cube regions. The fit adjusts one optical rotation, translation and focal length per camera and task, with a penalty on large offsets. Both Sort sessions use a single [pair of camera transforms](../../configs/ta_session/ta_refined_sort.yaml). I tested the Sort left fit against 722 usable projected green bounding boxes sampled every fifth frame around closure in the fit subset. A free translation improved approach at the expense of pickup and validation error. The final left fit fixes the mount position and optimizes optical rotation and focal length. The objective combines depth-based image registration, a penalty on deviations from the existing calibration and an extra weight on visible cube position and area near pickup. No per-episode parameters were fitted. Stack's candidate mounts worsened the fitting-set center metric. Its existing pose and focal length were retained.

[Lift and Lift Hold](../../configs/ta_session/ta_refined_lift.yaml) use a new right lens fit. Lift now blends blur with inverse depth between 115 and 260 mm without applying a color gain. The [Stack and Sort response](../../configs/ta_session/optics.yaml) was selected by testing four blur scales on 20 fitting episodes per task. The shared setting multiplies the earlier near and far standard deviations by 1.5 and 2.0. RGB transforms, joint offsets, drives, cube poses, policy weights and scoring rules are unchanged. All measured camera parameters are effective simulator settings. They are unsuitable as physical mounting instructions.

In the following tables, arrows run from the old to the current simulator. Center errors are Euclidean distances in native pixels on the common intersection of detections in the recording and both renders. The target is red on the right and green on the left. MAE uses all frames resized with area interpolation to 80 × 60. Visibility misses count disagreements in either direction. Sharpness shows the median for the recording, before and after. The statistic is the sum of squared Sobel magnitudes divided by the sum of magnitudes. Its target is the recording's value. Smaller sharpness alone is not a win.

| Camera | Frames | Common | Median center px | 90th pct. px | MAE at 80 × 60 | Visibility misses | Sharpness R / B / A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lift right | 296 | 272 | 16.4 → 15.0 | 36.5 → 33.9 | 44.62 → 44.08 | 3 → 2 | 60.0 / 442.0 / 58.2 |
| Stack right | 694 | 649 | 15.8 → 15.8 | 51.7 → 52.1 | 43.92 → 43.56 | 6 → 6 | 43.7 / 66.0 / 42.0 |
| Sort left | 1190 | 456 | 67.2 → 64.6 | 176.4 → 175.7 | 39.14 → 39.06 | 120 → 121 | 22.1 / 35.0 / 23.4 |
| Sort right | 1190 | 1009 | 34.4 → 33.4 | 101.4 → 100.6 | 50.05 → 48.83 | 57 → 52 | 38.4 / 59.4 / 38.0 |

**Reserved episodes**

| Camera | Frames | Common | Median center px | 90th pct. px | MAE at 80 × 60 | Visibility misses | Sharpness R / B / A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lift right | 60 | 56 | 17.2 → 16.5 | 32.5 → 26.4 | 46.19 → 45.80 | 1 → 1 | 64.0 / 468.3 / 65.1 |
| Stack right | 140 | 127 | 19.1 → 19.0 | 55.7 → 55.6 | 45.33 → 44.93 | 2 → 2 | 44.4 / 66.1 / 41.9 |
| Sort left | 240 | 84 | 70.6 → 70.6 | 204.2 → 207.3 | 39.26 → 39.19 | 33 → 33 | 20.9 / 35.0 / 23.3 |
| Sort right | 240 | 205 | 42.2 → 38.4 | 99.8 → 98.6 | 49.88 → 48.68 | 13 → 11 | 36.0 / 55.2 / 35.7 |

**Pickup frames across all recordings**

| Camera | Frames | Common | Median center px | 90th pct. px | MAE at 80 × 60 | Visibility misses | Sharpness R / B / A |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Lift right | 49 | 49 | 22.7 → 16.4 | 37.1 → 29.2 | 40.64 → 38.51 | 0 → 0 | 28.2 / 327.0 / 31.8 |
| Stack right | 99 | 98 | 11.1 → 10.9 | 31.3 → 30.7 | 35.39 → 35.16 | 0 → 0 | 28.4 / 46.4 / 31.5 |
| Sort left | 99 | 95 | 44.5 → 47.1 | 107.3 → 103.5 | 47.51 → 47.87 | 2 → 3 | 28.1 / 35.9 / 24.1 |
| Sort right | 99 | 99 | 25.3 → 24.6 | 55.5 → 55.5 | 38.82 → 38.27 | 0 → 0 | 34.1 / 45.3 / 30.2 |

**What improved and what did not.** The top-view episode mean improved on all 250 recordings. The depth filter brings Lift pickup sharpness from 327 to 31.8, close to the observed 28.2, while reducing median pickup error by 6.3 px. Sort right improves on the reserved set. Its carry median still worsens from 14.3 to 19.2 px. The left Sort approach improves from 45.6 to 42.5 px, but pickup worsens by 2.6 px. Its reserved median is essentially unchanged and its 90th percentile worsens. The new left fit improves focus and the full-archive median but does not establish better grasp alignment. The earlier audit quoted 67.6 px for the left wrist on all 457 original detections. The paired comparison above uses only the 456 common detections.

**Additional check near closure.** I also tested four other timestamps per reserved jaw interval, 11 and 5 frames before and 5 and 11 frames after the plateau begins. This checks 280 previously unsampled wrist frames from the same recordings. On visible targets, median error changes from 24.4 to 18.3 px for Lift (40 matches), 17.8 to 17.4 for Stack (76), 43.1 to 42.0 for Sort left (78) and 21.3 to 21.8 for Sort right (79). Mean 80 × 60 absolute channel error decreases for all four streams. These local checks reinforce why a single timestamp is insufficient.

All 250 first-terminal outcomes match the published fixture, including all 38 misses. Lift passes 50/50, Stack 85/100 and Sort 77/100. Lift Hold inherits the camera configuration but has no separate demonstration set in this audit.

The [paired measurements](../../experiments/records/ta-camera-comparison.csv) use suffixes `0` for the published profile and `1` for this update. The `xor` columns count visibility disagreements. They also include approach, carry, pre-release, post-release, visibility and area ratios. The centroid of a clipped color patch depends on shadows, printed faces, occlusion and grip as well as projection. Only compare identical timestamp sets, and always check visibility counts when interpreting distances.

## Next experiments and proposed acceptance criteria

These are engineering targets for the next comparisons. The TA materials do not specify visual error thresholds. Use the same frozen inputs, episode splits and detector for both versions. Compare by task, arm, phase and Sort camera session. Keep all failures in the evaluation.

1. **Left wrist and contact timing.** Label stationary finger corners, tape intersections and cube edges in both Sort sessions at approach, closure and transfer. Estimate timestamp offsets on moving frames and test on different episodes. Require at least 10% lower median landmark error in each session and at pickup, no increase in the 90th percentile, and no loss of more than one percentage point of visibility agreement. Reject a fit that only improves the background.
2. **Shadow and exposure.** Measure a patch under the overhead camera and a clear lower-table patch at 80 × 60. The original Sort B contrast was roughly 55 levels in video and 10 in simulation. The lower patch varied by about 15 levels within an episode versus 1 in simulation. Fit lighting first, then test temporal exposure separately. Aim for contrast within 10 levels and variation within 5 levels of the video, with no increase in full-frame MAE or cube disappearance rate.
3. **Tape, outlines and sampling.** Measure stripe centers and half-contrast widths on the same scan lines with the arm clear. Target median center error under 2 px on interior rails and 3 px on outer rails, width error under 2 px and bow error under 2 px. Keep the three map checks above at zero. Try a denser pinhole buffer only if the held-out tape metrics improve.
4. **Cube faces and materials.** Compare unoccluded masks by color and pose, including which face carries the printed mark. Fit the distribution of prints, roughness and grain without per-episode lookup. Require median area ratios of 0.9–1.1 on complete silhouettes, color-channel medians within 10 levels and wrist edge strength within 20% of the video. Report partial views separately.
5. **Physical misses.** Annotate the actual pickup, slip, release and qualifying dwell in the synchronized videos, starting with Sort 23 and 28 and including successful controls. Separate failure to lift from target-zone or dwell misses. Require better agreement with those annotations on disjoint episodes, grasp and release timing within three frames where visible, and no extra false successes. The archive provides no official per-episode success labels. Camera-only changes must preserve all 250 simulation outcomes.
6. **Closed-loop transfer.** After the visual tests, compare identical policy weights, preprocessing, chunk length, seeds and initial poses with only the camera model changed. Report paired successes, losses and confidence intervals per task. Image similarity and action replays cannot demonstrate a policy improvement on hardware.
