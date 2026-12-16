# Wrist alignment and contact timing

Use the experimental `ta_contact` profile to compare with the previous `ta_refined` profile. The default stays unchanged. All trials use recorded arm trajectories and gripper requests. No policy runs or hardware access are involved. The [camera criteria](camera-validation.md) apply to this comparison.

The [follow-up video review](ta-evidence.md) corrects the timing comparison for opening maneuvers, retries and recordings ending during a grasp. The tables here retain the original measurement method.

## Reproduce

From the repository root with the archived TA files installed, run

```sh
uv run --locked --extra lerobot-data python -m scripts.view_ta --setup ta_contact --task stack --episode 13
uv run --locked --extra lerobot-data python -m scripts.verify_ta_cameras --setup ta_refined --output runs/before.csv --contacts runs/before-contacts.csv
uv run --locked --extra lerobot-data python -m scripts.verify_ta_cameras --setup ta_contact --output runs/after.csv --contacts runs/after-contacts.csv
uv run --locked --extra lerobot-data python -m scripts.replay_ta_fixed --setup ta_contact --archive
```

The [outcome file](../../experiments/records/ta-contact-outcomes.csv) freezes this simulator run for regression testing. The original fixture supplies the same initial positions and yaw for both profiles. No outcome label enters the dynamics or scoring. We scored each tick at 240 Hz and retained the first terminal result. Auditing continued to the end of each recording for the images and contact diagnostics.

## What changed

- Sort uses a shared left lens fit across both sessions. It adjusts translation and aim with the same focal length. These are effective corrections for the simulated model. They cannot establish where the physical camera was mounted. The left color transform increases green separation while maintaining neutral gain. Near focus was retuned for Sort and Stack.
- A more vertical light and tighter directional shadow map recover shadows under the boom and gripper. Lift has separate intensity and shadow settings. The fixed lighting cannot reproduce automatic exposure.
- During archive replay, visual cube faces have a fixed orientation per task and color. Contact geometry and yaw remain independent of the printed mesh. In Stack 13 frame 115 the visible red 1 and plain green face now match the right wrist recording. Relative cube position and shadow shape still differ. The TA data does not label each printed face. Sort 23, for example, has a visible C that the fixed orientation misses. Seeded scenes retain normal specimen sampling.
- Sort left jaw damping changed from 0.42 to 0.46. No delay, force change, action edit, snap or grasp override was added. A one-frame delay traded a recovered Sort 64 for a lost Sort 7. A two-frame delay lost two earlier successes. Changing damping raised the median per-episode jaw tracking error from 0.415 to 0.449 percentage points.

## Physical replay and timing

| Task and cube | Replay successes | Matched intervals | Start within 3 frames | End within 3 | Both within 3 |
|---|---:|---:|---:|---:|---:|
| Lift red | 50/50 | 49 | 47 | 49 | 47 |
| Stack red | 85/100 | 98 | 96 | 89 | 87 |
| Sort red | 78/100 | 98 | 91 | 94 | 87 |
| Sort green | Same Sort runs | 93 | 85 | 87 | 83 |

At 30 Hz, three frames span 100 ms. Matched intervals require both a recorded near-closed jaw plateau and simulated two-jaw contact on that cube. Compare the first and last sampled hold against the longest plateau. Missing data stays in the overall denominator. Multiple contacts can include retries. The CSV counts separate spans. A plateau may continue until the clip ends, especially for Lift. These are timing proxies. Real first contact, slips and release require separate visual labels.

Sort green improved from 81 to 83 episodes with both endpoints within tolerance. Median signed errors remain one frame early at onset and two early at the end. Sort 28 was the only change in task outcome. Video shows green being carried and both cubes ending in the target zones. Simulated green contact spans 334–403 against recorded jaw frames 335–404. Sort 23 remains a clear miss, with no simulated green contact despite a visible transfer and jaw interval 232–276. The archive has no official per-episode verdicts. The visual check of the changed case supports it but cannot establish a full false-positive rate. Parameter screening included all Sort episodes, so these are in-sample timing results.

## Camera checks

All 5,550 frame keys match the previous audit. Mean absolute RGB error at 80 × 60 decreased for every stream. Values are 8-bit channel levels. At native resolution the direction of change is the same.

| Task | Front | Right wrist | Left wrist |
|---|---:|---:|---:|
| Lift | 25.28 → 23.90 | 44.07 → 38.00 | — |
| Stack | 19.95 → 15.89 | 43.56 → 38.95 | — |
| Sort | 23.34 → 22.40 | 48.83 → 41.76 | 39.06 → 36.44 |

The left alignment criterion **fails**. Below are green silhouette center errors in 640 × 480 pixels when both images have detections. Mismatch counts include one-sided detections. These automatic measurements are sensitive to shadows and occlusion. They only approximate independently annotated landmarks.

| Sort sample | Median | 90th percentile | Visibility mismatch |
|---|---:|---:|---:|
| Session A | 66.09 → 62.14 | 169.62 → 165.21 | 9.69% → 9.00% |
| Session B | 64.42 → 65.61 | 177.82 → 182.61 | 10.62% → 11.27% |
| Approach | 42.48 → 37.51 | 96.27 → 98.55 | 2.02% → 2.02% |
| Pickup | 47.10 → 46.00 | 103.46 → 102.40 | 3.03% → 3.03% |
| Transfer | 85.88 → 88.37 | 155.03 → 166.29 | 30.30% → 29.29% |
| Reserved episodes | 70.62 → 73.52 | 207.34 → 196.49 | 13.75% → 12.08% |

The session and pickup medians miss the 10% target. Reserved pickup median rose from 53.92 to 62.08 px. Session B also fails the upper-tail criterion. Visibility stays within one percentage point of baseline. At frame zero the strongest falling edge on the left finger scan lines (rows 390, 410, 430 and 450, columns 25–181) has a median absolute error of 10 px in A and 12 px in B. The previous low-contrast rendering often failed to resolve the edge. The new edge is still too far left. Session A includes backgrounds that confound this detector.

Sort B median frame-zero contrast between the clear patch and the boom shadow at 80 × 60 measures 55.14 against 55.48 in video. The median within-clip standard deviation of the clear patch is zero against 5.06 levels in video. Static contrast passes. Exposure variation narrowly misses the five-level tolerance. Mean wrist edge strengths are within 20% for all four wrist streams. Printed-face frequency, complete silhouette area, channel medians, tape widths and bow have not been independently certified in this run.

## Next experiments

1. Annotate both jaw corners, cube corners and tape crossings on the same frames, separating clean views from clipped ones. Fit lens pose using stationary landmarks first. Recheck the reserved episodes with identical visibility masks and require the original 10% improvement and tail criteria.
2. In Sort 23, locate first finger contact in both wrist and overhead video and compare with simulated pad separation and cube height. Annotate retries, transport and release separately across the remaining misses and successful controls. Require both endpoints within three frames and no additional false positives before adopting a contact model. A global video offset is inappropriate because the best observed offset changes by phase.
3. Derive printed-face frequencies from unoccluded views and estimate camera exposure from clear table regions. Evaluate the original material, tape and exposure thresholds before considering a default change. Verify policy transfer separately with fixed weights.
