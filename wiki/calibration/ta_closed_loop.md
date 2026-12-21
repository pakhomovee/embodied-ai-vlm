# Closed-loop TA calibration comparison

This experiment crosses the [three calibration hypotheses](ta_arm.md) with two frozen releases and multiple simulated robot geometries. Policies see the current rendered scene and measured joint positions, choose their own actions and observe the consequences. No demonstration trajectory, teacher, scripted grasp, home wrist adapter or recovery routine is supplied.

## Reading the comparison

**A** uses follower degrees. **B** applies offsets estimated with a fixed wrist camera center. **C** applies offsets estimated with a movable center. Each entry counts successful episodes. Each complete geometry has five paired seeds, so one episode moves its success rate by 20 percentage points. Pooled counts combine TA geometries with the same five seeds. The original course `track1` geometry is a separate control, excluded from pooled and paired comparisons. The shared seeds limit how much these differences can tell us about new scenes.

**Stopped after 382 completed trials.** Lift and Stack are complete. Sort includes five seeds on ta and ta_refined, partial ta_fixed and no movable trials. The 90 track1 control trials are complete. Rates use every completed episode. Paired diagnostics use only complete A/B/C triples for each policy. An em dash means no data.

MT-06 with B performed best on the TA variants, including on the movable geometry for Lift and Stack. MT-01 succeeded on the original control but failed on every completed TA trial. These results favor testing B as a complete vector and do not establish the true physical elbow angle.

### Lift

| Geometry | Policy | A | B | C |
|---|---|---:|---:|---:|
| ta | MT-01 | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |
| ta | MT-06 | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) |
| ta_fixed | MT-01 | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |
| ta_fixed | MT-06 | 1/5 (20%) | 4/5 (80%) | 2/5 (40%) |
| movable | MT-01 | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |
| movable | MT-06 | 1/5 (20%) | 5/5 (100%) | 3/5 (60%) |
| Pooled | MT-01 | 0/15 (0%) | 0/15 (0%) | 0/15 (0%) |
| Pooled | MT-06 | 7/15 (47%) | 14/15 (93%) | 10/15 (67%) |
| track1 | MT-01 | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) |
| track1 | MT-06 | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |

### Stack

| Geometry | Policy | A | B | C |
|---|---|---:|---:|---:|
| ta | MT-01 | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |
| ta | MT-06 | 4/5 (80%) | 5/5 (100%) | 5/5 (100%) |
| ta_fixed | MT-01 | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |
| ta_fixed | MT-06 | 3/5 (60%) | 5/5 (100%) | 3/5 (60%) |
| movable | MT-01 | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |
| movable | MT-06 | 1/5 (20%) | 5/5 (100%) | 3/5 (60%) |
| ta_refined | MT-01 | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |
| ta_refined | MT-06 | 2/5 (40%) | 3/5 (60%) | 2/5 (40%) |
| Pooled | MT-01 | 0/20 (0%) | 0/20 (0%) | 0/20 (0%) |
| Pooled | MT-06 | 10/20 (50%) | 18/20 (90%) | 13/20 (65%) |
| track1 | MT-01 | 5/5 (100%) | 5/5 (100%) | 4/5 (80%) |
| track1 | MT-06 | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |

### Sort

| Geometry | Policy | A | B | C |
|---|---|---:|---:|---:|
| ta | MT-01 | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |
| ta | MT-06 | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) |
| ta_fixed | MT-01 | 0/4 (0%) | 0/4 (0%) | 0/4 (0%) |
| ta_fixed | MT-06 | 3/4 (75%) | 3/3 (100%) | 2/3 (67%) |
| movable | MT-01 | — | — | — |
| movable | MT-06 | — | — | — |
| ta_refined | MT-01 | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |
| ta_refined | MT-06 | 3/5 (60%) | 5/5 (100%) | 5/5 (100%) |
| Pooled | MT-01 | 0/14 (0%) | 0/14 (0%) | 0/14 (0%) |
| Pooled | MT-06 | 11/14 (79%) | 13/13 (100%) | 12/13 (92%) |
| track1 | MT-01 | 5/5 (100%) | 5/5 (100%) | 5/5 (100%) |
| track1 | MT-06 | 0/5 (0%) | 0/5 (0%) | 0/5 (0%) |

### Changes on the same scenes

Each pair is wins / losses against A. A win means the correction turned a failure into success. A loss means the reverse. All other outcomes tied. The final columns count episodes with a recorded grasp at a control tick. Sort requires both arms to have registered a grasp at some point for this diagnostic.

| Task | Policy | B vs A | C vs A | Grasps A | Grasps B | Grasps C |
|---|---|---:|---:|---:|---:|---:|
| lift | MT-01 | 0 / 0 | 0 / 0 | 0/15 | 0/15 | 0/15 |
| lift | MT-06 | 7 / 0 | 3 / 0 | 9/15 | 14/15 | 10/15 |
| stack | MT-01 | 0 / 0 | 0 / 0 | 0/20 | 0/20 | 0/20 |
| stack | MT-06 | 9 / 1 | 5 / 2 | 17/20 | 20/20 | 20/20 |
| sort | MT-01 | 0 / 0 | 0 / 0 | 0/14 | 0/14 | 0/14 |
| sort | MT-06 | 3 / 0 | 3 / 1 | 11/13 | 13/13 | 12/13 |

## Evaluation protocol

* **Models.** The driver checks the local frozen releases against SHA-256 digests. MT-01 uses round 10 (`d7cf16a4`). MT-06 uses the round 20 ensemble (`42c43b25`) with its own episode-seeded member selection, shared by both arms. The home single-arm wrappers are bypassed to preserve native two-arm Sort.
* **Pairing.** Each policy and adapter sees seeds 9,000,000–9,000,004 on each geometry. These include familiar validation seeds. The analysis checks unique keys, identical object manifests and matching initial follower states within each geometry and seed. Each reset uses the corresponding simulator's task defaults. No adapter shifts the reset. Differences between geometries can change settled poses and camera input.
* **Loop.** A plan is predicted every five control ticks from four RGB and joint observations spaced five ticks apart. Images are area-resized to 192 × 144. The first observation fills missing history. Sort uses front, left wrist and right wrist with left then right joint rows. Both releases use their binary jaw decoder with current feedback every tick. Commands run at 30 Hz in simulated time with 240 Hz physics. The control loop uses the released targets and slew limits, maps them back to follower degrees, and feeds the actual applied target back into the next slew calculation. The clock follows simulator steps rather than host inference latency.
* **Scoring.** [Lift](../../src/so101/simulator/lift_env.py) requires a grasp with the cube underside at least 50 mm above the table within 300 steps. There is no three-second hold. [Stack](../../src/so101/simulator/stack_env.py) requires a prior red grasp followed by red supported on green, green on the table, release and stability for 120 physics ticks within 390 control steps. [Sort](../../src/so101/simulator/sort_env.py) requires simultaneous stable, released, supported placement of both cubes fully within the correct zones for 120 physics ticks within 1,350 control steps. The simulator scores transport separately. These deadlines and criteria differ from some published model evaluations.
* **Scope.** These are simulated degree-mode episodes under simulator reset conventions. They do not measure v2 console timing, physical calibration, or hardware success. A zero in five attempts is weak evidence about rare successes. Comparisons among geometry profiles also include changes in wrist optics and, for session refinements, appearance and dynamics.

## Reproduce

Use the project Python environment with SAPIEN rendering, PyTorch, torchvision, OpenCV, safetensors and both local checkpoint directories. The two releases are under `runs/iphone-sample/calibrated/mt01` and `runs/mt06/42c43b25`. Run from the repository root. The [driver](../../console/evaluate.py) resumes from the output by trial key. Use a new `--output` filename for an independent run after changing settings. The [comparison script](../../console/compare.py) reads the three saved files without model or simulator dependencies.

```sh
PYTHONPATH=src:. python console/evaluate.py --seeds 5
PYTHONPATH=src:. python console/evaluate.py --seeds 5 --refined-only
PYTHONPATH=src:. python console/evaluate.py --seeds 5 --control-only
python console/compare.py
```

[Main trials](../../experiments/records/ta-closed-loop.jsonl) · [Refined trials](../../experiments/records/ta-closed-loop-refined.jsonl) · [Control trials](../../experiments/records/ta-closed-loop-control.jsonl)

Each record includes the scene, starting state, terminal reason, step count and per-arm counts of control ticks with a detected grasp or a clipped arm command. The gripper is excluded from the clipping count.
