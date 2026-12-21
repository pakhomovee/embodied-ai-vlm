# Phase 4a · Frozen physics benchmark

**Decision — hold physics tuning.** All recordings have trajectory estimates. The reconstruction fails the independent-view and coverage requirements. Use these results for triage only. A high simulator score can coexist with an incorrect path.

[Interactive comparison](../../runs/phase4/index.html) · [Decision record](../../experiments/records/phase4-scorecard.json) · [Detailed metrics](../../runs/phase4/report.json) · [Reproduction and data dictionary](phase4a-data.md)

## Reading the comparison

Choose a task, object and camera. Each image strip has original video, A (estimated poses), B (free cubes with measured arm tracking) and C (an exploratory action interpretation). Moving the signal cursor selects the nearest available render. The image timestamp and signal timestamp are displayed separately. The split slider compares any replay against the original. Gray portions of the track are unknown and amber portions are predictions. The charts include these estimates so failures are inspectable. They do not enter the position score.

![Sort 8 at frame 252. The original, reconstruction, free replay and command proxy disagree about the green cube.](../../runs/phase4/frames/sort-8-left_wrist-252.jpg)

Sort 8 illustrates why calibrating against a fixed cube is unsafe. The archive shows the green cube already displaced before the nominal grasp. The reconstruction recovers much of that visual shift. Free replay misses the task. This does not distinguish an unobserved earlier contact from a state or actuator mismatch.

## Coverage and validation

The archive contains 67,343 recorded timestamps in 250 episodes. We accounted for 450 object trajectories and 125,752 object-frame rows including the Stack support cube. The evaluation split has 50 episodes, previously inspected during development. The table uses only those episodes. Each camera was removed and its visible outline predicted from the remaining evidence. Values are median / 90th percentile support error in native pixels. The coverage denominator is the frames with a detected patch and estimated tool proximity below 85 mm. This is a visibility proxy that depends on the reconstruction.

| Task and object | Grade A or B during visible interaction | Top withheld | Wrist withheld |
| --- | ---: | ---: | ---: |
| Lift red | 466 / 1,331 (35.0%) | 9.50 / 35.41 | 10.44 / 28.68 |
| Stack red | 1,311 / 3,769 (34.8%) | 7.26 / 28.65 | 13.64 / 35.62 |
| Stack green | 603 / 2,685 (22.5%) | 9.32 / 39.14 | 69.21 / 122.75 |
| Sort right red | 2,758 / 5,035 (54.8%) | 4.32 / 17.11 | 16.89 / 32.13 |
| Sort left green | 120 / 2,775 (4.3%) | 13.39 / 40.23 | 43.95 / 105.72 |

The targets were 80% coverage, top median ≤3 px and P90 ≤7 px, and wrist medians ≤12 px right or ≤25 px left. Only the Lift wrist median cleared its camera threshold. Large errors include predictions outside the image. No clipping hides those failures. Removing the overhead camera often leaves partial wrist silhouettes and no independent depth anchor. Withholding the left wrist frequently leaves only an occluded overhead view. Adjusting the reconstruction to use table intersections, multiple orientations and a closed-jaw height hypothesis reduced left withheld median error from about 161 px to 44 px. The reserved results were examined during this refinement.

The opening ten-frame position scatter has submillimeter medians on the usable subsets. This is conditional jitter. There is no independent survey of cube center coordinates, no absolute orientation record and no independent three-frame contact timestamps. The corresponding accuracy gates are unverified. The manually inspected [400 wrist samples and 100 intervals](../../experiments/records/phase4-review.csv) describe visual presence and co-motion. The assistant reviewed original-only strips at four times per jaw-selected interval. This is neither a blind human validation set nor a precise label of force, slip, release or liftoff. The failed attempts and clips ending in a hold remain in the archive.

[Matched-ray tests](../../runs/phase4/synthetic-motion.json) passed the ≤1 mm median and ≤3 mm P90 thresholds for the tested clean sequences. The lifting test scored 0.87 / 1.90 mm. In the 15-frame blackout, five frames were predictions and ten were unknown. These tests bypass real segmentation, optical uncertainty and complex contact. The [size and timing sweep](../../runs/phase4/report.json) covers 28–32 mm, the earlier camera fit, and ±0.5 and ±1 frame offsets. Different tasks favor different sizes on fitted views. Keep 30 mm and the existing offsets. No change to physical dimensions is supported.

## Free physics

The previous geometry and current candidate use the same commands, estimated starting poses, 240 Hz physics, task scoring and 30 Hz archive schedule. Each episode runs to its recorded end and retains its first terminal event. The measured first five channels are interpolated as finite drive targets. Recorded jaw requests are applied in percentage units. There are no post-initialization corrections to free cubes.

| Task | B, Phase 3a | B, Phase 3b | B, Phase 3b among likely visual successes | C, receiver-scale proxy |
| --- | ---: | ---: | ---: | ---: |
| Lift | 50/50 | 50/50 | 49/49 | 31/50 |
| Stack | 81/100 | 83/100 | 83/98 | 8/100 |
| Sort | 78/100 | 77/100 | 58/74 | 4/100 |

C applies the archive action through the simulator drive interface with the receiver's joint spans. The historical leader mapping is unknown. This is a sensitivity experiment. It cannot establish actuator accuracy or policy success. TA console availability and repeated-frame schedules were kept separate.

Among 74 likely successful Sort episodes, the right arm showed an opposing grasp with elevation in 72 and the left in 63. This proxy can count a brief lift that never completes transfer. The scorer still checks both placements and stability. The 58/74 agreement has a Wilson 95% interval of 67.7–86.2%. Stack achieved 83/98 (76.3–90.5%). The archive has one clearly labeled failure. Stable placement, support and retention cannot be independently established in all clips.

The following conditional comparisons aggregate each episode's median position disagreement on usable frames, then report the median, P90, worst and a 95% bootstrap interval for the median in mm. Large selection bias makes comparisons between rows unreliable.

| Reserved object | Episodes | Median | P90 | Worst | Interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lift red | 10 | 2.27 | 2.99 | 3.00 | 1.73–2.70 |
| Stack red | 20 | 1.98 | 3.24 | 6.54 | 1.77–2.20 |
| Sort right red | 20 | 9.78 | 22.86 | 229.32 | 6.47–14.88 |
| Sort left green | 19 | 3.90 | 7.81 | 23.74 | 3.07–4.82 |

Only two reserved Sort-left episodes had usable transport measurements. The low all-phase median cannot certify transport. Contact, release, slip, drop and retry timestamps are candidates. Missing comparisons and additional events are retained in the event match tables. The event-recall and physical precision targets remain unverified.

## Stability and anomalies

All 50 repeated nominal episodes had identical sampled cube positions, joint positions and terminal results. Single-factor changes flipped outcomes in 0/120 Lift, 6/440 Stack and 21/480 Sort trials. These flips affected four Stack and six Sort episodes. Of the 27 changes, 21 came from translations, three from yaw and three from jaw timing. In Sort 28, moving green +1 mm along Y changed a successful replay into a missed grasp with a peak path difference of about 302 mm. Sort 23 now succeeds in both baselines despite its historical miss. Inspect each variant before extrapolating.

Both nominal configurations together produced 2,005,732 cube ticks. Stack 92 in Phase 3a triggered two persistent penetration flags at ticks 765–766. The reported minimum separation was −2.34 mm. A separate convex separating-axis calculation found a minimum −1.75 mm in the inspection window. [Raw contact checks](../../runs/phase4/spot-check.json) cover Stack 92 and Sort 28. This discrepancy warrants checking contact reporting conventions. It does not prove a solver defect. Six replays without the logger reproduced every sampled cube pose and terminal event. Other plausibility checks are screens, not proofs of conservation or continuous collision detection.

## Priorities before and during Phase 4b

1. **Restore independent observation coverage first.** Review ambiguous Sort-left and Stack support tracks at full resolution, including Stack 63 where green is moved instead of red. Add independently timed multi-view labels and explicitly model occluding jaws. Preserve unknown intervals. Do not fit hidden events as truth.
2. **Check actuator mapping and free-space tracking.** The Sort left gripper lags the measured-pose kinematic reference by 3.76 mm median and 8.68 mm P90 versus 1.58 and 3.86 mm on the right, using all ticks. These are position discrepancies, not time delays. Resolve receiver scaling and tracking before attributing misses to friction.
3. **Inspect first contact and collision geometry.** Prioritize Sort 28 and 68, plus Stack 92. Initial translations accounted for 21 verdict changes. Compare rendered pads, cooked geometry and jaw position at first load.
4. **Only after these checks**, isolate sliding friction, pad compliance, torsional resistance and release. Require improvements on independently supported trajectory phases and rerun all task and perturbation gates. No coefficient has been inferred from simulator impulses.
