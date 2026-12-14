# Diagnostics and small training runs

[Experiment register](README.md) · [Local CPU measurements](../wiki/training/bc-results.md) · [GPU development comparison](chunk-bc.md)

These studies check the simulator, data and training implementation. They use small samples, known cases or recorded inputs. Keep their denominators separate from autonomous development scores.

## Scene and physical references

| Study | Observation |
|---|---|
| [Lift camera registration and rendering](../wiki/simulation/reconstruction.md) | On one real recording, fitting four tabletop landmarks reduced RMS error on two held-out landmarks from 24.1 to 4.7 px. The fitted pose was specific to the reconstruction. Seed 3 reached bilateral contact without a stable lift. Four lighting rigs and 4 / 32 / 128 samples per pixel were compared. Median front/wrist pair times were 1.0 / 3.6 / 14.5 s on the M4 CPU path tracer. |
| [Lift reference](../wiki/simulation/tasks/lift.md#reference-demonstration-and-replay) | Seed 887 reached a grasped 5 cm crossing in 133 commands. |
| [Stack reference](../wiki/simulation/tasks/stack.md#cross-platform-reference-check) | Seed 3 reached support and release but settled 6.14 mm off center under emulated Linux x86-64, failing the 5 mm check. The original targets gave 0.99 mm on macOS. Revised waypoints in `f763e73` achieved 3.06 mm at step 233 and 1.31 mm at step 235 respectively. Nine pan perturbations per host passed. The scorer was unchanged. |
| [Sort reference](../wiki/simulation/tasks/sort.md#reference-and-replay) | The single archived simulated example is a scripted success in 346 commands. The reference uses seed 37. The course has 100 dual-arm recordings. Neither is part of Lift or Stack BC. |

The original GPU preflight reported one failed physical Stack reference test and one skip among 71 tests. The reference fix above changed the scripted targets and failure reporting. It did not improve a learned policy. See [the demonstration replay experiments](demonstrations.md) for the effects of command conversion on operator trajectories.

## Training checks

Earlier local Lift and Stack checks exercised the single-command BC-to-PPO handoff and actor reload. The six retained v3 CPU directories below each ran **one epoch** with seed 42, batch size 16, 32 × 32 images, width 32, four heads, a one-layer decoder and five predictions. Lift used train / validation demo seeds 55 / 60. Stack used 50 / 55. Each simulator check ran for six steps on seed 600000 and scored zero. The logged base revision was `d3fc170` during v3 development, so that revision alone cannot reproduce these working-tree checks.

| Directory under `runs/` | Task | Variation | Workers | Train / validation decoded L1 | Train KL |
|---|---|---|---:|---|---:|
| `bc-v3-smoke-a1` | Lift | Full command, absolute | 1 | 0.4346 / 0.2658 | — |
| `bc-v3-smoke-a2` | Lift | Relative, keyframes | 0 | 0.0655 / 0.0442 | — |
| `bc-v3-smoke-a2-repeat` | Lift | Relative, keyframes | 1 | 0.0643 / 0.0404 | — |
| `bc-v3-smoke-b0` | Stack | Deterministic ACT | 1 | 0.1469 / 0.2038 | — |
| `bc-v3-smoke-b1` | Stack | ACT with CVAE and auxiliary heads | 0 | 0.1490 / 0.2156 | 7.521 |
| `bc-v3-smoke-b1-visual` | Stack | ACT with CVAE and auxiliary heads | 1 | 0.1478 / 0.2122 | 7.641 |

Both B1 records have auxiliary supervision enabled. These runs cannot estimate the independent contribution of the CVAE or visual losses. The two A2 smoke runs changed worker count. They do not form a repeat across training seeds.

### Single-demo fits

[check_bc_fit.py](../scripts/check_bc_fit.py) used 16 windows from one complete demonstration, frozen pretrained visual features, 96 × 72 input, a two-layer relative decoder and 150 AdamW updates. All four checks exceeded the required 70% loss reduction.

| Task | Local CPU initial → final | VM CUDA initial → final |
|---|---|---|
| Lift | 0.3869 → 0.0482 | 0.3869 → 0.0460 |
| Stack | 0.3860 → 0.0361 | 0.3850 → 0.0471 |

The [local verification record](../wiki/training/bc-results.md#implementation-checks) also covers v1/v2 output compatibility, matching split assignments and maximal relative round-trip error of 0.00001526 native units over the release. A separate interrupted two-epoch CPU training check matched uninterrupted tensors and logs with zero workers and simulation disabled. Synthetic intervention export exercised video and tables with mocked physics verification. No collected corrections were trained.

## Replay and execution

The A0 traces used Lift 610005 and 610080, Stack 610046, 610055 and 610061, and ten common development seeds ending 003, 014, 015, 018, 029, 032, 036, 086, 091 and 099.

| Task | Cases | Mac CPU pickup by 300 / full | VM pickup by 300 / full | Pickup disagreements |
|---|---:|---|---|---:|
| Lift | 12 | 1 / 0 | 3 / 1 | 4 |
| Stack | 13 | 2 / 1 | 3 / 0 | 3 |

Local replay of Lift 610005 and Stack 610046 exactly reproduced the local recordings. Stack 610046 completed locally at step 174. The VM's fresh A0 traces agreed with its historical pickup-by-300 and terminal outcomes on all 25 cases. On the VM, replaying recorded inputs on CUDA and replaying recorded physical commands showed no recorded differences across all 25. CPU inference on those same VM inputs differed at step zero in all 25, with maximum issued difference 0.18049 native units. This isolates an inference difference. The cross-machine contribution of physics and rendering remains open.

**A0 GPU execution sweep.** Each cell with counts uses the same 20 selection seeds. The ensemble combined predictions for the same control tick with coefficient 0.01. Jitter is mean absolute second command difference divided by per-joint slew.

| Mode | Lift pickup by 300 | Lift 5 cm | Lift hold | Stack pickup by 300 | Stack full | Jitter Lift / Stack |
|---|---:|---:|---:|---:|---:|---|
| Execute 5 | 3 | 2 | 0 | 5 | 0 | 0.120 / 0.136 |
| Execute 3 | 4 | 3 | 0 | 4 | 0 | 0.131 / 0.137 |
| Execute 1 | 2 | 2 | 1 | 1 | 0 | 0.128 / 0.094 |
| Ensemble | 2 | 2 | 1 | 4 | 0 | 0.006 / 0.008 |

Ensembling reduced jitter substantially. The small sweep gives no clear universal execution choice. The [earlier CPU sweep](../wiki/training/bc-results.md#execution-probes-on-selected-cases) used just two Lift and three Stack cases. No A1 or A2 sweep appears in the archive. Development p95 for A1/A2 was 10.0–12.6 ms per policy call, including queued commands. End-to-end control latency remains unmeasured.

**Expert handoffs.** Local A0 took over Lift validation seed 15 at height after step 222 and Stack seed 10 after pickup at step 143. Both timed out at 390. Stack recorded supported release with no stable dwell and ended 14.0 mm off center. The expert earned the prefix events. Full held-out handoff comparisons remain pending.

## Offline action probes

The [offline evaluator](../src/so101/evaluation/offline.py) sampled unaugmented starts every five steps. The GPU export includes horizon 1, 5, 15 and 30 results by phase and provenance. The table uses **the first five commands after sequential limiting** at the selected epochs, with 539 Lift and 542 Stack validation starts. Arm error is averaged across five joints. Grip error is in percentage points. Direction counts expert movements above one degree or percentage point.

| Task | Actor | Arm MAE (°) | Grip MAE | Direction | Commands clipped | Median autonomous pickup time |
|---|---|---:|---:|---:|---:|---:|
| Lift | Copy last target | 0.58 | 1.25 | — | — | — |
| Lift | A0 | 3.69 | 7.80 | 46.8% | 43.8% | 5.97 s |
| Lift | A1 | 4.10 | 6.38 | 50.0% | 49.3% | 5.35 s |
| Lift | A2 | 0.64 | 1.74 | 79.6% | 0.9% | 11.17 s |
| Stack | Copy last target | 1.01 | 2.26 | — | — | — |
| Stack | A0 | 3.94 | 10.00 | 54.4% | 45.7% | 5.00 s |
| Stack | A1 | 3.60 | 6.24 | 52.3% | 35.1% | 6.57 s |
| Stack | A2 | 1.05 | 3.04 | 73.2% | 0.9% | 11.14 s |

The final column uses only autonomous episodes reaching pickup, five per A2 task. A2 began moving on every reset. Its small offsets may preserve commands too long. Direction alone cannot establish movement magnitude. Compare issued and proposed increments around closure before attributing the delay to copying. On Stack carry windows specifically, gripper MAE was 14.15 for A0, 6.24 for A1, 1.97 for A2 and 0.82 for copying. The [first-step probes](../wiki/training/bc-results.md#offline-reproduction-with-the-historical-weights) also compare measured opening and commanded grip.

## Visual and spatial probes

Swapping one input across demonstrations at a corresponding phase tests sensitivity. Values are validation chunk L1 for the selected A1 policies using one window per eligible episode. See [A0 probes](../wiki/training/bc-results.md#offline-reproduction-with-the-historical-weights) and the [earlier investigation](../wiki/training/bc-study.md#why-these-experiments) for the historical samples.

| Phase | Episodes | Original | Front swapped | Wrist swapped | Command swapped |
|---|---:|---:|---:|---:|---:|
| Lift approach | 9 | 0.0936 | 0.1322 | 0.1011 | 0.0979 |
| Lift closure | 9 | 0.0728 | 0.1062 | 0.0707 | 0.0766 |
| Stack closure | 10 | 0.1004 | 0.1101 | 0.0955 | 0.1088 |
| Stack carry | 10 | 0.0898 | 0.1239 | 0.0901 | 0.0966 |
| Stack release | 10 | 0.0870 | 0.1139 | 0.0836 | 0.1153 |

The front view was influential during approach and carry. Wrist swaps had small effects on these windows. Command swaps were especially disruptive during release. These interventions cannot establish which input caused a rollout failure.

Local reconstruction of Lift reset positions suggests spatial bias. Above the arm centerline at *y* = 119 mm, A1 grasped 24/51 times and A2 grasped 2/51. At or below it, A1 grasped 5/49 and A2 grasped 16/49. The GPU export lacked positions. Treat these local reconstructions as exploratory and verify them against GPU reset manifests before using them to target collection.
