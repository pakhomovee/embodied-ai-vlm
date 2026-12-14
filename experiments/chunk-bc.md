# Chunk BC on Lift and Stack

[Experiment register](README.md) · [Run IDs and hashes](records/runs.csv) · [Every epoch](records/learning-curves.csv) · [All development episodes](records/episodes.csv)

**Question.** Does supplying the last issued command help keep the cube grasped? Given that input, is it better to predict future absolute targets or changes from a fixed command?

## What changed

| Model | Command input | Targets | Revision | Run directory under `runs/` |
|---|---|---|---|---|
| A0 | None in the network | Absolute | `d3fc170` | `{task}-chunk-bc-v1-s42` |
| A1 | All six previous issued targets | Absolute | `f763e73` | `bc-v3/{task}-A1-5-s42-base` |
| A2 | Same as A1 | Chunk-relative | `f763e73` | `bc-v3/{task}-A2-5-s42-base` |

A0 is the first chunk study, with v2 checkpoints. A1 and A2 are the v3 action study. Each task had its own actor. Every policy used the last issued target in its execution limiter. A2 also used it as the fixed anchor for all 30 predictions. At offset *k* from zero, the predicted offset scale was the smaller of the joint range and *(k + 1)* times its per-step slew limit. The [codec](../src/so101/policy/chunks.py) reconstructs absolute commands before sequential limiting. A2 never integrates one prediction into the next.

**Shared recipe.** Front and wrist RGB and measured joints from steps *t − 5* and *t*. Resize to 192 × 144. Shared ImageNet ResNet-18 with spatial tokens, width 192, six heads, three decoder layers and dropout 0.1. Predict 30 joint targets and execute five per query at 30 Hz control. Use masked L1, phase-balanced sampling, temporally synchronized augmentation, AdamW with head / backbone learning rates 0.0003 / 0.00003, weight decay 0.0001, gradient norm limit 1, batches of 32 and two workers. See the [architecture and equations](../wiki/training/bc-study.md) and [launcher](../scripts/run_bc_study.py).

**Data.** The [curated simulation release](demonstrations.md) supplied 31 / 9 Lift and 40 / 10 timed Stack train / validation episodes. Seed 42 determined both the parent split and training randomness in A0. The v3 trainer fixed the split independently at 42 and used training seed 42. A0 and A1 differ in trainer revision and selection rule as well as command input. A1 versus A2 is the cleaner comparison.

## Training and selection

All six runs completed 20 epochs. Each sequence below is the number of timely pickups out of 20 selection resets at epochs **1, 5, 10, 15, 20**. Every selection report recorded zero full successes. L1 is the mean error in normalized absolute command space at the selected epoch. A2 optimizes a separate relative objective.

| Task | Model | Pickup counts | Selected epoch | Train L1 | Validation L1 | Copy L1 |
|---|---|---|---:|---:|---:|---:|
| Lift | A0 | 0, 1, 1, 0, 3 | 20 | 0.0184 | 0.0762 | 0.0416 |
| Lift | A1 | 0, 6, 2, 0, 2 | 5 | 0.0375 | 0.0782 | 0.0416 |
| Lift | A2 | 0, 0, 0, 1, 0 | 15 | 0.0144 | 0.0406 | 0.0416 |
| Stack | A0 | 1, 3, 0, 5, 5 | 20 | 0.0216 | 0.1075 | 0.0658 |
| Stack | A1 | 1, 4, 4, 6, 5 | 15 | 0.0250 | 0.0995 | 0.0658 |
| Stack | A2 | 0, 2, 2, 1, 3 | 20 | 0.0171 | 0.0641 | 0.0658 |

- A0 ranked full success, pickup by 300, grasp, contact and lower validation L1. The v3 [trainer](../src/so101/trainer/bc.py) ranks pickup and completion separately, with physical command error as the final tiebreaker. In all four v3 runs both roles chose the same epoch and produced identical development episodes.
- Lift A1 fell from 6/20 selection pickups to 8/100 on development. Its validation L1 improved to 0.0710 by epoch 20 while selection pickups fell to 2/20. On Stack A1, moving-joint directional accuracy fell from 81.7% to 52.3% between matched unaugmented training and held-out five-command windows. The generalization gap warrants repeated runs.
- A2 nearly matches the error of copying the previous command. Over the first five issued targets, copying actually has lower mean arm and gripper errors. See [offline and timing probes](diagnostics.md#offline-action-probes).

## Autonomous development

Each row covers the same 100 resets within a task, 610000–610099. The selection rule uses the 300-command pickup deadline. The 225-command result measures earlier pickup. “Any” extends through the episode, including late pickups. All failures were timeouts.

| Task | Model | Contact | Grasp | Pickup ≤225 | Pickup ≤300 | Any | 5 cm ≤300 | Full |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Lift | A0 | 54 | 27 | 10 | **13** | 14 | **11** | 1 |
| Lift | A1 | 66 | 29 | 7 | 8 | 10 | 4 | 3 |
| Lift | A2 | 75 | 18 | 0 | 0 | 5 | 0 | 0 |
| Stack | A0 | 87 | 55 | 12 | 13 | 15 | — | 0 |
| Stack | A1 | 84 | 51 | 22 | **28** | 29 | — | 0 |
| Stack | A2 | 84 | 35 | 2 | 2 | 5 | — | 0 |

### Lift

The original target was a grasped height crossing. A0 leads on that outcome. To see the cost of the extra hold requirement, count episodes by the longest continuous hold reached at any point in the 13 s rollout.

| Model | Any 5 cm crossing | ≥0.5 s | ≥1 s | ≥2 s | ≥3 s |
|---|---:|---:|---:|---:|---:|
| A0 | 11 | 5 | 4 | 2 | 1 |
| A1 | 5 | 3 | 3 | 3 | 3 |
| A2 | 3 | 2 | 0 | 0 | 0 |

Seven of A0's ten failed height crossings logged a speed interruption. A1 often failed earlier. In 19 of its 29 grasp episodes red never cleared 2 cm. A2 made all five pickups and all three height crossings after 10 s. The three A1 holds versus one A0 hold are too few to establish an improvement (paired exact *p* = 0.625). A0 and A1 shared no timely Lift pickups.

### Stack

A1 converted 28/51 grasps to timely pickups, compared with 13/55 for A0. On the 32 resets where both grasped, A1 made 21 timely pickups and A0 made 10. Across all resets A1 gained 22 and lost seven, a **15 percentage point improvement** (two-sided exact McNemar *p* = 0.0081). The Wilson 95% interval for 28/100 is 20.1–37.5%. These exploratory tests are unadjusted for multiple comparisons and measure a single training seed.

The strict centering threshold explains only part of the challenge. Of 29 A1 episodes with any pickup, the closest horizontal distance while carrying had a median of 21.9 mm. Four came within 5 mm, seven within 10 mm and eleven within 15 mm. Three recorded support on green, only one recorded both support and a ≤5 mm approach, and **zero recorded supported release**. These events need not coincide. The distance counts describe approach geometry only. Recomputing a different success predicate would require the physics traces.

The [rollout diagnostics](../src/so101/evaluation/rollouts.py) sample support and release after a confirmed pickup at control boundaries. The [scorer](../src/so101/simulator/stack_env.py) checks simultaneous conditions on every physics tick. For A2, 30/35 grasp episodes stayed below 2 cm. One episode recorded supported release and still timed out.

### Replays worth inspecting

| Task and reset | Actor | Observation |
|---|---|---|
| Lift 610005 | A0 | Longest hold about 2.15 s. |
| Lift 610033 | A1 | Completed the full hold. |
| Lift 610030 | A2 | Late pickup. |
| Stack 610096 | A1 | Final offset 2.38 mm, no recorded support. |
| Stack 610042 | A1 | Support without supported release. |
| Stack 610039 | A2 | Supported release, zero final dwell and 58.8 mm final offset. |

**Next comparisons.** Transfer the saved actors from verified grasp and pickup, plus height for Lift. Keep the remaining step budget. Compare A1 execution with queues of three and five and temporal ensembling on selection seeds. Then run a matched current-code A0 and the deterministic and variational ACT references. Repeat credible finalists with seeds 43 and 44 before confirmation. The best pickup count is still below the [initial 30/100 milestone](../wiki/training/bc-study.md#promotion).
