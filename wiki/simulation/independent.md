# Independent wrist and arm checks

**Decision — retain Phase 3b.** The offline corrections improve individual measurements but fail to transfer reliably. Physics, controller settings, image timing and active camera and arm profiles remain unchanged. The earlier 250 free replays were reused. No new free replay or perturbation campaign was run.

Open [the local viewer](../../runs/independent/index.html) for the original images, overlays and point export. The [scorecard](../../experiments/records/independent.json) includes coefficients, camera configuration hashes, lag sweeps, period comparisons and paired episode uncertainty. All sample statistics from the stat function are count, median, P90 and maximum. Historical episodes have already been inspected. This remains a development benchmark.

## Jaw calibration

All 100,869 wrist timestamps across 350 streams and 250 demonstrations were indexed. The measured percentage and action request are separate. A 0.25 percentage point grid maps the existing calibrated percentage through mechanical stops to angle and opposing CAD surface gaps. The three sections are at local Z of −98, −90 and −76 mm. Also reported is the minimum over 17 sampled sections. These are X extents at fixed Z, with no pad compliance or independent physical scale verification. Missing sections are undefined. At 30% on Lift the model gives 8.66° and about 29.8 mm at Z = −90 mm.

11,012 of 33,526 Sort-left measurements fall below the configured 14.27% floor. Median undershoot is only 0.057 percentage points and maximum 0.564. A count of clipped readings alone cannot establish angular bias.

Patch and vertical-edge detectors must agree within 12 pixels on moving jaw X. Fit only strong, nonrepeated detections before the recorded approach cutoff, in a restricted opening range. Development excludes episode remainders 1 and 3 modulo five and all historical test episodes in each group. Fit offsets over ±3 frames in 0.1-frame steps, then compare zero, slope, direction, piecewise slope and a separate linearized pivot perturbation. Each timing estimate can absorb motion and detector bias. None establishes sensor exposure time. The direction model adds an intercept, reading slope and clipped signed speed to the nominal angle. The viewer shows timed Phase 3b and this diagnostic candidate.

| Arm | Fit frames | Nonrepeated test marks | Median px before → after | P90 px before → after | Reserved automatic median px before → after |
|---|---:|---:|---:|---:|---:|
| Lift right | 65 | 15 | 12.13 → 5.30 | 16.06 → 11.23 | 24.20 → 18.47 |
| Stack right | 57 | 14 | 21.98 → 5.71 | 27.71 → 10.37 | 31.76 → 20.17 |
| Sort left | 690 | 11 | 12.72 → 10.09 | 20.77 → 19.54 | 15.01 → 9.34 |
| Sort right | 32 | 5 | 7.05 → 3.68 | 14.85 → 11.61 | 22.19 → 28.53 |

Eleven repeated test images are visible for review and excluded from the table. The automatic metric uses edge X and patch Y, which may measure a different point. Only nine reserved Sort-right automatic detections passed. Averaging the other two right-task corrections and applying them to the excluded right task gives 6.70, 14.80 and 15.27 px for Lift, Stack and Sort. Sort-right regresses on transfer. This rules out adopting that shared correction. No fresh human annotation or full-range physical jaw calibration was available.

## Stationary tape and recording periods

From 259,066 dark line candidates retain 19,208 edges in pairs. Association uses the earlier mount profile, approximate strip locations, projected widths of 11–21 mm and at least 9 mm of overlap. Lock edge identities across comparisons. The target uses local samples from development overhead maps with separate Sort periods. Errors are signed table-normal-to-strip distances at segment midpoints in mm, not full position errors. Coverage is 38 Lift, 76 Stack and 99 Sort episodes per Sort arm. Occluded and ambiguous edges are missing. Association depends on the mount prior, so scores for that profile may be optimistic. No independent audit establishes strip identity precision.

Two vertical and two horizontal strips in first overhead frames locate a change at Sort episode 49 on both axes. The median shift between periods is +27.75 px horizontally and −4.50 px vertically. This establishes image displacement, with camera movement and table changes still confounded.

| Sort measure | Early | Late | 95% interval for late minus early episode medians |
|---|---:|---:|---:|
| Left unified cube center, pooled px | 38.98 | 22.91 | −43.51 to +9.24 |
| Right unified cube center, pooled px | 12.99 | 10.50 | −6.14 to +6.90 |
| Left Phase 3b tape, median of episodes in mm | 7.20 | 7.05 | −0.97 to +0.89 |
| Right Phase 3b tape, median of episodes in mm | 2.80 | 2.60 | −0.55 to +0.14 |

The intervals resample episodes independently within periods, 2,000 draws with seed 42. The center sample has ten reserved episodes per arm per period. At equal approach offset, no cube pairs matched across all five joints within even 5° and jaw readings within five percentage points. For tape, matching the same edge with 2° limits yields only five distinct episode pairs per arm. Left distances are 8.04 and 8.42 mm. A wider 5° filter changes the population. No justified period-specific wrist change follows.

## Mechanical hypotheses and independent check

Train on development tape with equal aggregate weight per episode, robust residual weighting and bounded regularized linearized least squares. Recompute nonlinear projections on validation and reserved data. The 56 coefficients are camera translation and rotation, joint zeros, fractional spans, two tilt components per axis, three origin offsets per link, link length, reach-dependent angle and direction-dependent angle. Bounds are in scripts/independent/mechanics.py. The last two are proxies. Origins and lengths overlap mathematically. Singular values are recorded and individual coefficients are not physically identified.

| Reserved Sort left | Phase 3b | Joint zeros | All terms |
|---|---:|---:|---:|
| Early tape median mm | 6.13 | 2.71 | 2.21 |
| Late tape median mm | 7.56 | 2.93 | 2.39 |
| Early stationary outline median px | 28.65 | 29.83 | 27.69 |
| Late stationary outline median px | 7.62 | 24.24 | 16.96 |

The combined fit improves median per-episode tape error by 4.44 mm early and 4.77 mm late across ten reserved episodes each. Validation outline medians worsen from 11.15 to 18.43 px early and 25.07 to 32.56 px late. Reserved outlines cover only 36 frames from two early episodes and five from one late episode. Uncertainty intervals are suppressed below three episodes. Right-arm reserved Lift and Stack outline medians also regress under the combined fit. The cube-outline check uses stationary table-supported cubes and is separate from the unified center comparison.

At nine previously sampled loaded Sort ticks, the recorded path interpolated to 240 Hz yields zero unsigned shoulder–gripper mesh distance in all nine. Driven poses give two intersections and seven gaps between 0.060 and 0.361 mm. Link transforms were checked against both contact-local coordinates within 0.01 mm. This measures nominal collision surfaces at selected simulation ticks. Zero cannot distinguish touching from penetration, and no real contact force or deflection was measured.

**Next priority** is to verify the folded shoulder geometry and the encoder-to-link transform against visible rigid housing features, then expand matched stationary cube evidence near grasp. Keep the two overhead maps. Require improvement on both tape and independent cubes across periods, and repeatable jaw transfer, before changing defaults or using these fits for physics tuning.

## Reproduction

Use the existing original demos, geometry samples, phase4 observations and ticks, unified atlases, stationary tracks, rows and contact checkpoints. Use a fresh output directory when changing source archives or detectors. Extraction caches resume by filename.

```sh
for stage in extract edges jaw tape mechanics periods clearance review report
do
  .venv/bin/python -m scripts.independent.$stage || break
done
.venv/bin/python -m unittest tests.test_independent_geometry tests.test_unified tests.test_paired_arm
```

Local outputs under runs/independent include jaw_observations, jaw_geometry, tape_observations, kinematic_residuals, calibration_metrics and sort_periods as compressed Parquet. Task IDs 0/1/2 denote Lift/Stack/Sort. Left is 1 for the left arm. Frames and episode indices are zero-based. Time is seconds at 30 Hz. Joints are degrees except jaw percentage. Velocities are per frame. Tape rows use mm and cube rows use pixels. Review points export as native image XY pixels. A sample montage shows Lift, Stack, Sort left and Sort right in that order. The first three crops show tips and the last three show detected tape.

## Overhead placement ablation

[Comparison viewer](../../runs/independent/overhead/index.html) · [Raw measurements](../../experiments/records/overhead-ablation.json)

Keep the unified wrist optics, mount, joint path, jaw, timing, cube yaw and lighting fixed within each episode. Render the same four historical left-wrist approach frames in each of 20 reserved Sort episodes. Only green cube XY changes. These are rendered initial scenes with measured arms, so actual pre-grasp displacement can contribute to residuals. The baseline reproduces the previous individual errors within 0.028 px. No repeated image contributed to the matched baseline vs tape sample.

Scan the four main stationary strips in the first overhead frame of each of 100 episodes. Backproject with the existing period profile and form a common reference from equal-weight early and late development medians. Fit a small planar translation and rotation to alternating samples per episode. Evaluate on intervening samples of those same strips. This measures relative registration, with shared strip and optical biases still possible. Median held-out tape residuals drop from 0.188 to 0.065 mm early and 0.188 to 0.055 mm late. These are internal consistency errors, not absolute physical accuracy. Median cube center corrections are 0.27 and 0.28 mm.

| Period | Matched frames | Wrist median px before → after | P90 px before → after | Episodes improving |
|---|---:|---:|---:|---:|
| Early | 38/40 | 38.98 → 35.95 | 172.86 → 172.14 | 7/10 |
| Late | 40/40 | 22.91 → 22.63 | 58.78 → 61.10 | 4/10 |

The gap change is −2.75 px with a 95% episode bootstrap interval of −10.05 to +4.95 px (5,000 draws, seed 42). A separate reconstruction using nonrepeated complete overhead silhouettes in the first 12 frames, planar fit error under 7 px, and the same tape correction gives 40.69 and 19.98 px. Neither test establishes that residual overhead placement explains the period gap.

For a deliberately mismatched control, project the archived green center at 15 mm into its period's camera, then invert that pixel using the opposite period's profile. Early median error rises from 35.62 to 84.74 px on 36 matched frames. Late rises from 22.91 to 149.87 px on 40 frames. This tests placement sensitivity, not the historical procedure used to create the archived table. A top camera change alone has no effect on a wrist image if scene geometry stays fixed.

Reproduce with the existing unified and Phase 4 caches. The two render commands require SAPIEN GPU access.

```sh
.venv/bin/python -m scripts.independent.overhead
.venv/bin/python -m scripts.independent.overhead render
.venv/bin/python -m scripts.independent.overhead render late
.venv/bin/python -m scripts.independent.overhead_report
```

## Session matching and one wrist calibration per arm

[Interactive wrist comparisons](../../runs/independent/sessions/index.html) · [Session assignments and numerical results](../../experiments/records/sort-session-fit.json)

The Sort archive uses front view sort_A for episodes 0–48 and sort_B for episodes 49–99. Independently of the episode number, I scored the fraction of dark samples along four projected tape centerlines in frame zero under each existing overhead profile. All 100 assignments agreed with replay. The smallest winning margin was 35.75 percentage points. The profiles were developed on this archive. This is a consistency check, with no hardware serial number identification.

For each wrist I fitted a single optical origin, optical rotation and focal length across both sessions. I held the distortion, PCB model, timing, arm and jaw geometry fixed. The baseline here is the experimental unified profile used for the previous 38.98/22.91 px comparison. No simulator defaults changed. The diagnostic YAML in runs/independent/sessions is excluded from active profiles.

The solver uses the recorded arm path, frozen initial cube positions with 30 mm edges, nonrepeated approach silhouettes, the previously matched tape strips, and fixed finger constraints. The left constraint uses historical fit landmarks. The right constraint preserves its existing predicted fingertip because no Sort-right fit labels were available. Observations from 42 through 7 frames before closure may include actual cube displacement or occlusion. Penalize clipped silhouettes only when predicted support falls short. Weight sessions equally and episodes equally within session. Fit excluding validation and reserved episodes plus flagged episodes. Compare three tape weights on validation outline and tape medians and P90 in both periods. Historical test finger values are diagnostic only. The highest tape weight won for both arms. Left corrections reached several search bounds, so these fitted values cannot be treated as physical measurements.

I rerendered both the baseline and the candidate on the same 160 reserved wrist frames using the original specimen settings. Baseline center errors reproduced the archived values exactly. There were 141 matched detections. Earlier experiments have inspected these episodes. The final table reports the median visible color centroid error in pixels and median perpendicular tape error in mm. Tape is a separate sample.

| Wrist and session | Matched frames | Center before → after | P90 before → after | Tape before → after |
|---|---:|---:|---:|---:|
| Left A | 38 | 38.98 → 42.44 | 172.86 → 176.20 | 5.66 → 4.43 |
| Left B | 40 | 22.91 → 22.46 | 58.78 → 60.02 | 7.72 → 6.68 |
| Right A | 35 | 12.99 → 13.16 | 19.00 → 18.49 | 2.40 → 2.28 |
| Right B | 28 | 10.50 → 10.25 | 30.62 → 30.27 | 2.06 → 1.96 |

Only two of ten early left episodes improve. The median paired episode change is +2.13 px with a 95% resampling interval from +0.69 to +3.78 px. Reject this candidate for policy observations. A better experiment would first separate stationary from displaced cubes using multi-view tracking, then test arm posture against multiple static references. These errors combine scene, arm, timing, visibility and camera effects.

Run after the earlier independent and unified stages. Rendering requires GPU access.

```sh
.venv/bin/python -m scripts.independent.session_fit
.venv/bin/python -m scripts.independent.session_render
.venv/bin/python -m scripts.independent.session_report
```
