# Behaviour cloning results

**14 December 2026.** The [experiment register](../../experiments/README.md) covers the single-command BC study and all six full GPU chunk runs. A0 leads on Lift height (11/100 by step 300). A1 leads on Stack pickup (28/100 by step 300), with zero completed stacks. A2 reduced offline error but produced zero timely Lift pickups and two timely Stack pickups. See the [paired comparison](../../experiments/chunk-bc.md) and [VM reproduction checks](../../experiments/diagnostics.md#replay-and-execution). The historical and local measurements below predate that comparison.

## Historical development benchmark

The original VM reports are `runs/{lift,stack}-chunk-bc-v1-s42/development.json`. The historical review is `runs/chunk-bc-v1-s42-review/review.html`. All rates below are counts out of 100 autonomous episodes. The development cases have already informed design decisions.

| Task | Contact | Grasp | Pickup ≤225 | Pickup ≤300 | Any pickup | Height ≤300 | Full |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lift | 54 | 27 | 10 | 13 | 14 | 11 | 1 |
| Stack | 87 | 55 | 12 | 13 | 15 | — | 0 |

Earlier train, validation and copy-command chunk L1 were 0.0184 / 0.0762 / 0.0416 on Lift and 0.0216 / 0.1075 / 0.0658 on Stack. The two checkpoint roles in each later A1/A2 run chose the same epoch.

## Local verification on 13 December 2026

These results come from Apple M4, CPU inference, SAPIEN Vulkan via MoltenVK, Torch 2.15.0, Torchvision 0.29.2 and SAPIEN 3.0.3. Local artifacts are under `runs/bc-v3-local/` and are excluded from Git. Use the same code, weights, data and VM for canonical comparisons.

### Offline reproduction with the historical weights

The [offline runner](../../scripts/diagnose_bc.py) evaluated unaugmented starts every five steps. The first-step direction metric counts joints whose expert displacement exceeds one physical unit. Clipping is the fraction of proposals changed by the command adapter in at least one joint.

| Task / split | Starts | First-step clipping | Moving-joint direction correct | Issued gripper MAE (pp) |
|---|---:|---:|---:|---:|
| Lift train | 1,885 | 56.4% | 70.0% | 2.35 |
| Lift validation | 539 | 87.4% | 34.0% | 5.92 |
| Stack train | 2,316 | 59.6% | 77.9% | 2.27 |
| Stack validation | 542 | 95.0% | 49.3% | 5.67 |

On Lift hold frames, copying the previous command, using the measurement and using the limited model prediction gave 0.00, 7.12 and 4.88 pp gripper MAE. On Stack carry these were 0.20, 18.70 and 7.80 pp. The sampling stride explains why the precise estimates can differ from the original investigation. Raw per-joint errors, measured and previous-command baselines and all horizons are in `lift-offline.json` and `stack-offline.json`.

| Validation phase | Unmodified chunk L1 | Swap front | Swap wrist |
|---|---:|---:|---:|
| Lift approach | 0.0897 | 0.1305 | 0.0921 |
| Lift closure | 0.0735 | 0.1076 | 0.0723 |
| Stack closure | 0.1170 | 0.1209 | 0.0998 |
| Stack carry | 0.1125 | 0.1557 | 0.1131 |

One middle window per episode and phase was eligible for a cyclic swap. Sensitivity to the front image was clearest during Lift and Stack carry. A small or negative change under wrist swaps is inconclusive about the value of the wrist camera.

### Closed-loop reproducibility

With five-action execution, the local autonomous traces cover the five specified seeds plus ten additional development seeds per task. The VM column uses those exact rows of the earlier development reports.

| Task | Cases | Local pickup ≤300 / full | VM pickup ≤300 / full | Cases disagreeing on pickup ≤300 |
|---|---:|---:|---:|---:|
| Lift | 12 | 1 / 0 | 3 / 1 | 4 |
| Stack | 13 | 2 / 1 | 3 / 0 | 3 |

Same-host replays of Lift 610005 (390 steps) and Stack 610046 (174 steps) had zero measured difference in the compared network chunks, commands, RGB pixels, joints and object coordinates. Contact and outcome events matched. The comparison used recorded observations for inference and the original applied commands for physics. The origin of the cross-host discrepancy is still open. Replay the same files on CUDA before changing the simulator.

### Execution probes on selected cases

Lift used 610005 and 610080. Stack used 610046, 610055 and 610061. Jitter is mean absolute second difference normalized by joint slew. Autonomous clipping uses the policy's own history. Offline clipping uses the expert history, so their denominators and states differ.

| Task | Mode | Pickup ≤300 | Full | Clipping | Jitter |
|---|---|---:|---:|---:|---:|
| Lift | 5 | 0/2 | 0/2 | 3.1% | 0.115 |
| Lift | 3 | 0/2 | 0/2 | 1.0% | 0.073 |
| Lift | 1 | 1/2 | 1/2 | 1.3% | 0.095 |
| Lift | Ensemble | 1/2 | 1/2 | 0.0% | 0.008 |
| Stack | 5 | 1/3 | 1/3 | 3.7% | 0.153 |
| Stack | 3 | 1/3 | 0/3 | 2.7% | 0.167 |
| Stack | 1 | 0/3 | 0/3 | 1.8% | 0.115 |
| Stack | Ensemble | 2/3 | 0/3 | 0.3% | 0.009 |

Ensembling smoothed commands in these cases. Five-step execution produced the only Stack completion. Use the full paired selection sweep before choosing a mode.

The expert handoff smoke checks transferred Lift at height on validation seed 15 after 222 steps and Stack at pickup on validation seed 10 after 143 steps. Both suffixes timed out. These two examples verify the diagnostics and carry no autonomous evaluation weight.

### Implementation checks

- The split matched the previous manifests including excluded parents. Across 12,046 Lift and 14,188 Stack starts, the maximum physical error after relative encoding and reconstruction was 0.00001526 degrees or gripper percentage points.
- With frozen pretrained visual features and 16 sampled windows from one episode, normalized relative L1 after 150 updates fell from 0.3869 to 0.0482 on Lift and 0.3860 to 0.0361 on Stack.
- Reduced CPU runs used one training and one validation trajectory, 32 × 32 images, width 32, one decoder layer, horizon 5 and a six-step simulator check. Lift A1 and A2 and Stack B0 and B1 completed an epoch and exported actor checkpoints. A2 also exercised keyframe sampling, and B1 exercised the posterior and auxiliary heads.
- All 67 repository tests passed, including physical reference trajectories, scoring, causal masking, job recovery and freeze checks. A separate direct comparison against commit `d3fc170` produced identical outputs for both saved v2 actors and a generated v1 fixture on the same tensors.
- Interrupting the CPU trainer just before the second optimizer checkpoint and then resuming reproduced the uninterrupted two-epoch actor tensors and metric log exactly. This check used zero data-loader workers and disabled simulation evaluation.
- Both intervention export paths passed synthetic video and table round-trips with the physics verifier mocked. Actual takeover collection and verification remain conditional on full study results.
- No new human interventions, GPU finalist training, independent confirmation or reserved test evaluation are included here.
