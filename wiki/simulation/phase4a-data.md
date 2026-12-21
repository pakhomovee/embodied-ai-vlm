# Phase 4a · Reproduction and data dictionary

[Results and decision](phase4a.md) · [Pipeline](../../scripts/phase4) · [Local output](../../runs/phase4)

Use the project environment with the real LeRobot archive, Phase 3 calibration assets and the Phase 2 frame equality CSV. The GPU runner uses SAPIEN and the current station assets. If the decoded equality cache is missing, regenerate it with `python -m scripts.demo_frame_reuse`. Run from the repository root.

```sh
.venv/bin/python -m scripts.phase4
.venv/bin/python -m unittest tests.test_phase4
.venv/bin/python -m scripts.phase4.render sort 8 252
```

The last command produces full-resolution, four-column strips for all available cameras in the frames directory. Supply more frame numbers for additional views. The local HTML viewer uses 320 × 240 previews at the start, near each jaw plateau and at the end. Offline charts include every sample. Keep index.html, series/ and frames/ together.

The driver resumes existing checkpoints and checks the previous provenance manifest when present. Archive the output directory before running a different calibration or changing inputs. Model code and configuration hashes are in provenance.json. Nominal and perturbation manifests contain the resolved profile hash, input digest, seed, first terminal status and body order for each run. PHYSICS_WORKERS controls the number of replay processes. This run used five for measured motion and two for the action sensitivity. The full local run including checkpoints and earlier diagnostics used about 2.7 GB. The human-readable results and validation tests live in the repository. Large generated files are local.

## Representation

All metric trajectories use the simulator table frame in meters, seconds and radians. Each pose has three XYZ coordinates followed by a scalar-first unit quaternion. Vector fields use zero-based numeric suffixes. The reconstruction optimizer internally uses millimeters. Joint drive coordinates use URDF radians, while native jaw readouts use percentages. Report summaries use mm, degrees, frames or pixels as labeled. Task IDs 0/1/2 mean Lift/Stack/Sort. In numeric tables, profile 0/1 means Phase 3a/3b and role 0/1 means red/green for objects, right/left for arms. Numeric IDs are stored as exact small integers in float columns. Tick zero is the initialized scene before stepping. A recording of N frames produces 8(N−1)+1 samples per body.

| Table | Contents |
| --- | --- |
| [real_trajectories](../../runs/phase4/real_trajectories.parquet) | One object per frame. Pose, evidence class, uncertainty proxies, observed gripper transforms and jaw percentage, per-camera residual, area, near-repeat and nominal time. |
| [simulation_ticks](../../runs/phase4/simulation_ticks.parquet) | One cube per tick for B, both calibrations. Includes pose, velocity, rotational velocity, bounds, kinetic and mechanical energy, contact flags, jaw grasp, pose relative to each tool and plausibility flags. |
| [robot](../../runs/phase4/robot.parquet) | Measured path interpolated to ticks, simulated joint positions, velocities, applied drive positions, tracking error and gripper discrepancy. |
| [contacts](../../runs/phase4/contacts.parquet) | Contact points oriented toward the cube, normals, impulse vectors, normal and tangential magnitudes, solver separation and post-step relative point velocity. Join other_id to the zero-based names array in nominal.json. Cube-cube interactions appear from both perspectives. |
| [contact_intervals](../../runs/phase4/contact_intervals.parquet) | Per-body uninterrupted loaded tick ranges, contact and interruption durations, impulses and minimum separation. A loaded contact exceeds 10⁻⁸ N·s normal impulse. |
| [interaction_events](../../runs/phase4/interaction_events.parquet) | All arm and cube pairings. Mode real identifies inferred candidates. Start/end and uncertainty bounds are frame indices, inclusive. Censored intervals reach the analysis cutoff. |
| [event_matches](../../runs/phase4/event_matches.parquet) | One-to-one nearest event comparison against candidate intervals. Missing simulated events retain null error and fail the within-three test. Additional simulated events appear in report.json. |
| [physics_metrics](../../runs/phase4/physics_metrics.parquet) | Per object and phase, including pre-grasp displacement and gripper-relative drift, sample availability, first sustained divergence and a low-confidence hypothesis. |
| [outcomes](../../runs/phase4/outcomes.parquet) | First terminal outcome per run, existing visual label, cutoff and split. clip_end means no task success or fall before archive end. |
| [perturbations](../../runs/phase4/perturbations.parquet) | One row per observed cube per trial. Count distinct task, episode and variant to avoid double counting. Perturbation comparisons use the 30 Hz samples and actual tick-level terminal events. |

The action_proxy directory has separate tick, robot, contact and interval tables for C. No proxy verdict enters official scoring. Ticks and outcomes use full recorded lengths. Visual comparison metrics stop at the reviewed pre-intervention frame in flagged Sort clips. The 150/50/50 split uses episode index modulo five, with 1 for validation and 3 for reserved evaluation.

## Measurement model

The extractor decodes each stream once and saves compressed target contour polygons, hull edges and corner candidates, a bright marking candidate in crop coordinates, visibility area and a repeated-frame proxy. Original masks can be approximated by filling the polygons. Face identity is unverified. Only the largest color component is retained. The position fit uses 16 projected support directions, including extrema at visible corners, and one-sided constraints at cropped edges. No printed symbol is used to infer absolute orientation. Camera-specific joint interpolation and Phase 3b radial inversion apply before fitting. Effective camera offsets are the Phase 3a estimates. A mean decoded RGB difference at or below 0.1 is excluded from independent observation weighting. This proxy can also suppress truly stationary observations.

Table seeds search 18 yaw hypotheses. Two additional height hypotheses are used where appropriate, based on the supporting cube and the gripper. The fit alternates robust silhouette updates, a local temporal smoothness term, a table lower bound and weak position priors. Multiple wrist orientations are tried when edges are usable. The arm is a soft initializer. No simulated trajectory is supplied to reconstruction. Occlusions, changing camera poses, contact and falling are not fully identifiable with this method. The A render only sets poses in its own display scene. B and C never use those estimates to move simulated cubes.

Quality codes 0/1/2/3 are A/B/C/D. A requires consistent views, B uses constrained geometry, C is a prediction or partial hypothesis, D is unknown. A complete blackout becomes D after five frames. D coordinates are visualization placeholders. Never score C or D as truth. Uncertainties are diagonal curvature proxies conditional on model assumptions. They are not calibrated confidence intervals.

The first sustained mismatch is three consecutive A/B samples exceeding 5 mm. Candidate states generally require three samples. Short impacts and simulated first touch are retained. Jaw-and-wrist motion cues are kept separate from inferred 3D grasps. A visual carry cue requires a closure, early patch visibility and repeated visual consistency as the tool moves. It does not establish a loaded grasp. A retry requires a reopening between observed holds. Relative slip candidates require over 3 mm or 10° for three samples during closure. Drop intention cannot be inferred. No event in these tables constitutes an independent force measurement.

A solver contact mask uses bits 1 for table, 2 for arm and 4 for another body. Support ID is the candidate upward-facing contact body index plus one, with zero for none. Task scoring uses the original stricter support rules. Plausibility bits are 1 nonfinite state, 2 bottom more than 3 mm below table, 4 penetration above 2 mm for at least seven ticks, 8 unsupported acceleration disagreement above 2 m/s², 16 rotation above 45° over eight ticks, 32 free mechanical energy increase above 0.1 mJ and 64 grasp with no load. Flags identify candidates for inspection. Continuous tunneling, force and energy transfer cannot be verified solely by these checks.

The detailed report uses arrays of count, median, P90 and maximum. Fractions contain numerator, denominator and Wilson interval endpoints in percent. Episode-median intervals use 2,000 bootstrap resamples with seed 42. The positional scores condition on A/B evidence. Phase 4b targets are blocked where independent accuracy, event labels or sample coverage are inadequate.
