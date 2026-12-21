# Phase 4b · Cube motion and contact

**Decision — retain the baseline.** The top-view projection now uses a consistent millimeter convention. Keep the existing wrist calibration, two Sort overhead placements, physical parameters, scoring and recorded inputs. The tested lower-friction material recovered two Stack tasks but lost three Sort tasks, including Sort 23, and increased sensitivity to initial conditions.

[Replay viewer](../../runs/phase4b/index.html) · [Decision record](../../experiments/records/phase4b.json) · [Original Phase 4a benchmark](phase4a.md)

## Does dynamic replay improve localization?

Each value below is a median visible cube centroid error in native wrist pixels. The reserved approach sample uses frames 24, 18, 12 and 8 before recorded closure. Match detections across all six render modes and omit repeated images. The 141 Sort detections came from 160 sample frames. Development has previously inspected these episodes. A color centroid shifts under truncation, shadow and occlusion.

| Task | Matched | Frozen cube | Reconstruction | Simulated cube only | Simulated arm only | Free physics | Lower friction |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sort left A | 38 | 38.98 | 17.07 | 41.76 | 33.38 | 35.87 | 36.98 |
| Sort left B | 40 | 22.91 | 12.51 | 21.75 | 21.74 | 25.96 | 26.71 |
| Sort right A | 35 | 12.99 | 6.84 | 13.56 | 20.25 | 17.62 | 17.62 |
| Sort right B | 28 | 10.50 | 8.06 | 11.78 | 24.98 | 21.57 | 21.57 |
| Lift right | 40 | 13.58 | 7.06 | 13.58 | 13.80 | 19.66 | 19.66 |
| Stack right | 80 | 8.98 | 7.04 | 8.98 | 9.85 | 11.30 | 10.84 |

Frozen, reconstructed and simulated-cube-only scenes use measured arm poses. The simulated-arm-only scene uses reconstructed cubes. The last two columns use uncorrected 240 Hz physical trajectories. Recorded exposure offsets are applied to all panels. The reconstruction uses the displayed image as evidence, including uncertain hypotheses for visualization. Its low residual cannot independently validate the trajectory. The simulated-arm-only column indicates a substantial effect of tracking on the right. Differences are coupled and cannot be summed.

![Sort wrist examples](../../runs/phase4b/examples.jpg)

### Sort 8

The simulated moving finger first loads green at tick 1605, approximately frame 201. By frame 252 the simulated green center moved 59.4 mm, with about 41 mm in the negative Y direction. The real cube was partly hidden. Its tracking grade at 252 is D. The 3D discrepancy cannot be established to millimeter accuracy.

![Top view with projected bounds](../../runs/phase4b/sort8.jpg)

Gray shows the original silhouette. Green traces visible color. Orange and purple show baseline and experimental cube geometry. For each of 16 image directions, a hidden part of the object can reduce visible extent. Observed pixels beyond the predicted silhouette still contradict that prediction, subject to segmentation and calibration errors. Across 27 fresh frames with a detected patch at least 150 px² and excursion beyond 10 px, the median maximum excess was 38.89 px against the opening outline, 29.40 px against free physics and 14.71 px against the trial. This is a one-sided image constraint, with no unique depth solution.

The excursion screen covered 98 left and 99 right episodes with usable samples during the 90 frames preceding closure. Twelve left episodes and one right episode showed three excursions within six frames. Rotation, human movement and color contamination can also trigger it. Review these as candidates. No simulated trajectory supplied the detection labels.

## Tracking and evidence quality

The original projection call passed camera heights and translations in mm with a default reference plane of 0.015, effectively placing the plane at 0.015 mm. The new call explicitly uses 15 mm. This changes optical reconstruction only. Original saved Phase 4a estimates were preserved. Recomputing those old estimates with current code will use the corrected convention.

The new tracker uses both overhead poses, shared unified wrist profiles and original timing offsets. It estimates overhead XY and yaw with robust refinement of 16 contour supports and 30 mm cube geometry. Use unobstructed, fresh table observations with area above 1,300 px², fit error below 6 rectified pixels and both tools more than 55 mm away. Stack stops using this table override after first approach. Near interaction the multiview solver uses the recorded arm and soft motion hypotheses. Up to five unsupported frames may be interpolated. Longer unsupported intervals remain unknown. Unknown estimates stay available in diagnostic renders. Derivatives and physical position scores exclude them.

There are 125,752 object-frame rows across all 450 trajectories. 65,336 are A/B estimates, 9,495 are short predictions and 50,921 are unknown. Grades are conditional evidence classes. The uncertainty terms are proxies. Absolute position, true 3D orientation, actual force, coefficient identification and precise contact or slip timing remain unverified.

| Reserved object | A/B near interaction | Opening jitter mm | Withheld top median / P90 px | Withheld wrist median px |
|---|---:|---:|---:|---:|
| Sort green, left | 585/2,703 (21.6%) | 0.16 | 13.44 / 40.45 | 41.96 |
| Sort red, right | 2,778/4,990 (55.7%) | 0.10 | 4.15 / 17.34 | 19.98 |
| Lift red | 501/1,201 (41.7%) | 0.15 | 9.41 / 34.87 | 12.41 |
| Stack red | 1,398/3,552 (39.4%) | 0.16 | 7.30 / 29.35 | 14.87 |
| Stack green | 752/2,563 (29.3%) | 0.28 | 9.27 / 39.08 | 68.81 |

The coverage denominator uses fresh detected color from any camera within 85 mm of the estimated tool position. This proxy varies with reconstruction. Held-out checks blank the omitted features before solving and require another fresh view. These checks cover cross-view observations, a different population from the approach centroid table. All groups miss 80% coverage and the withheld image targets. Only two reserved left Sort episodes have supported transport comparisons. The 95 visual carry cues in the left recordings cannot independently establish a stable 3D grasp. Estimated event intervals can split at occlusions, and unmatched simulated events are retained. The timeline cannot yet establish real recall.

## Physical experiments

The primary baseline uses measured arm drive targets at 30 Hz, recorded jaw requests and eight 240 Hz PhysX steps per frame. This tests measured-motion tracking. Historical leader command semantics remain unresolved. No action-driven calibration was inferred. The frozen unified camera configuration had already reproduced all 250 Phase 3b physical runs. A control rerun for the 24 screened episodes matched every saved arm and cube tick and terminal event exactly.

The sensitivity screen used 16 development and eight validation Sort demonstrations. Each experiment changes one factor, leaving drive targets, mass, inertia, yaw, gravity, clock, initial state and task criteria fixed.

| Trial | Development successes / 16 | Validation successes / 8 |
|---|---:|---:|
| Control | 11 | 8 |
| Sectioned convex jaw shapes | 11 | 7 |
| Passive jaw flex | 11 | 7 |
| Stiffness ×1.25, damping ×√1.25 | 12 | 8 |
| Jaw damping ×0.85 | 13 | 8 |
| Cube material friction ×0.70 | 12 | 8 |
| Cube material friction ×1.30 | 11 | 8 |

The lower-friction experiment reduced conditional validation position disagreement on both arms. Resolved static/dynamic cube coefficients changed from 0.90/0.80 to 0.63/0.56. These are input material values, not independently measured contact-pair coefficients. Changing the cube material affects table, finger and cube interactions together. On the full reserved subset, median per-episode conditional disagreement fell from 11.77 to 9.77 mm on left green and rose from 11.24 to 13.20 mm on right red.

| Task | Baseline success | Trial success | Baseline flipped outcomes | Trial flipped outcomes |
|---|---:|---:|---:|---:|
| Lift | 50/50 | 50/50 | 0/120 | 0/120 |
| Stack | 83/100 | 85/100 | 6/440 | 10/440 |
| Sort | 77/100 | 77/100 | 21/480 | 30/480 |

Stack gained 55 and 69. Sort gained 5, 78 and 94 but lost 6, 23 and 27. All 50 identical executions matched exactly. The other 1,040 runs vary one cube X/Y by ±1/2 mm, yaw by ±3°, or one jaw stream by ±1 frame. No nominal run triggered the implemented nonfinite, deep reported contact for seven ticks, rapid rotation or persistent unsupported acceleration screens. These screens cannot prove continuous collision avoidance, conservation of energy or correct physical contact.

The contact audit retains 3,601 intervals across both variants and all arms and objects. It uses loaded points above 0.00001 N s and records motion through eight ticks following the interval. Any intervening contacts can contribute. Orthographic diagrams show actual cooked shapes, signed separating-axis gaps and contact normals at first and peak load. PhysX reports contacts during the step, while mesh poses are sampled after the step. A difference between reported separation and the geometric gap does not itself imply an invalid collider. No permanent hitbox change is supported.

## Reproduction and data

The following commands require the original archive, original Phase 4a observations and ticks, geometry samples, frozen configuration files and SAPIEN GPU access. Start a fresh output directory when changing an input or detector. Per-episode jobs resume by filename.

```sh
for stage in track measure render screen pilot_report regression compare intervals excursion colliders robust report
do
  .venv/bin/python -m scripts.phase4b.$stage || break
done
.venv/bin/python -m unittest tests.test_phase4b tests.test_phase4 tests.test_independent_geometry
(cd runs/phase4b && node ../../scripts/phase4b/check_viewer.js)
```

All derived artifacts live under runs/phase4b. The real_trajectories table uses meters, seconds, radians, XYZ and quaternion WXYZ. Task IDs 0/1/2 are Lift/Stack/Sort. Quality 0/1/2/3 maps to A/B/C/D. The velocity columns are XYZ linear and angular velocity from symmetric central differences modulo cube symmetry. Overhead coordinates are in mm and require the table_candidate flag. Simulation ticks retain the Phase 4a schema. The experimental nominal traces are split across pilot and regression. Use the candidate resolver in the regression module. The final pilot manifest enumerates the scored variants.

The interaction_events, trial_events, event_alignment, physics_metrics, trial_metrics, visible_excursion, contact_response, sensitivity and perturbations tables are compressed Parquet. Event alignment maximizes ordered matches within 15 frames of the estimated interval and retains misses and extras. The report's image statistic arrays list count, median, P90 and worst. Paired episode summaries use 2,000 bootstrap draws, seed 42. The full viewer includes 250 signal sets and 948 sampled image comparisons for 58 episodes including every reserved episode. It can select arm, cube, camera, contact and first discrepancy. No sampled frame is substituted for an unavailable image without showing the actual frame number.

**Next calibration priority.** Use partial contours and visible rigid housing features to bound the relative jaw and cube positions throughout first load. Test the contact direction in Sort 8 and the lost transfer in Sort 23. Separate table sliding from finger retention before adjusting friction again. Recover independent height evidence before attempting physical mass, rotational resistance, compliance or release identification.
