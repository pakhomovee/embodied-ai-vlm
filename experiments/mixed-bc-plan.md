# Mixed simulation and real behaviour cloning for SO-101

**Study protocol, 14 December 2026.** Ten initial runs on training seed 42. Implementation and reduced CPU checks completed. Full GPU comparisons pending. [Run on the VM](../wiki/training/runbook.md#mixed-data-and-measured-pose-study) · [Experiment register](README.md) · [A0–A2 results](chunk-bc.md) · [Demonstration audit](demonstrations.md) · [Real release](../wiki/data/real-bc.md)

We want to answer two questions independently.

1. Does replacing some simulated training examples with real demonstrations improve autonomous Lift and Stack at the same training budget?
2. With the data fixed, does predicting arm movement from the measured pose improve acquisition and placement?

## Why start with absolute targets?

The console accepts joint positions. The network can predict positions or offsets as long as we reconstruct positions before execution. All three previous policies saw the current measured joints. Only A1 and A2 also fed the last issued command to the network.

Let `q_t` be the measured pose before acting, `p_t` the previous issued command (initially `q_0`), and `u[t+k]` the expert target at offset `k = 0…29`. Each prediction in a chunk uses the same reference.

| Model | Predicted quantity in physical units | Timely Lift pickups | Timely Stack pickups |
|---|---|---:|---:|
| A0 | Absolute target | 13/100 | 13/100 |
| A1 | Absolute target, conditioned on `p_t` | 8/100 | 28/100 |
| A2 | Offset from `p_t` for all six joints | 0/100 | 2/100 |
| Proposed measured-state variant | Offset from `q_t` for the arm, absolute gripper | Untested | Untested |

These are paired development resets, one training seed, pickup by command 300. A2 reduced decoded validation L1 versus A1 on both tasks, yet rarely picked up in time. A0 also achieved the most Lift height crossings (11/100). No model completed Stack. Absolute targets give us the strongest existing controls for these objectives. The A2 result leaves the measured-pose question open.

### Why changing the reference alone would fail

The [observation builder](../src/so101/policy/observation.py#L23) stacks the old pose, current pose and previous command. The [A2 codec](../src/so101/policy/chunks.py#L44) takes the last entry. In physical units it decodes each joint as

```text
D[k] = min((k + 1) × per_command_limit, joint_range)
proposal[k] = p_t + D[k] × tanh(output[k])
```

The [limiter](../src/so101/actuator/targets.py#L33) bounds changes between **issued commands**. The arm can lag behind them, and a cube can prevent the gripper from closing. At frame 249 of Stack training parent `stack-11-hh1m759v`, the measured opening was 24.034% while both the previous and next targets were 8.105%. Holding that request needs zero change from the previous command and a −15.929 percentage point residual from the measured opening. With a ±10 point output bound around the measurement, the smallest possible prediction would be 14.034%.

I checked every pre-action row in the curated simulation training split. The table counts first targets outside the proposed output interval on at least one joint. Arm and gripper counts overlap.

| Task | Starts | Outside around previous command | Outside around measured pose | Arm affected | Gripper affected |
|---|---:|---:|---:|---:|---:|
| Lift | 9,367 | 0 | 4,288 (45.8%) | 4,076 | 1,677 |
| Timed Stack | 11,507 | 0 | 7,427 (64.5%) | 6,463 | 3,867 |

To reproduce, join each release's `provenance.json` on `original_episode` to [the parent split](records/parents.csv) by task and episode. Keep train rows in frame order within each episode. Compare `action[t]` with `observation.state[t]` and separately with `action[t-1]`, using the initial measurement at reset. Count rows where any absolute difference exceeds the [configured limits](../configs/training.yaml#L1) of `[3, 4, 4, 3, 3, 10]` plus `0.0001`. This measures what a bounded output can express. It says nothing about the success rate of an unrestricted residual model.

## Stage 1 — Prepare and verify the data

- Verify both release manifests through the [download workflow](../configs/download_dataset.yaml). Keep `lerobot-v3-bc-v1/sim` frozen at split seed 42, including excluded parents. Lift has 31 train and 9 validation episodes. Timed Stack has 40 and 10. Exclude `stack_unrestricted` because it reuses Stack parents. Keep height-only prefixes, simulated hold extensions and assisted Stack suffixes identifiable.
- The [real reader](../src/so101/data/real_demos.py) handles `lerobot-v3-real-bc-v1/real/{lift,stack}` with 50 Lift and 100 Stack episodes. It verifies the pinned files, camera roles, dimensions, video offsets, timestamps, joint order, adapter settings and edit flags. The release projected commands through the adapter while preserving recorded RGB and measurements. Recorded commands are proxies for intended targets. The tables cannot verify follower calibration, physical issuance or terminal success.
- The release provides episode IDs without session groups. Hold out 20% of whole episodes per task. Save assignments with seed 42 before sampling windows. Fit any statistics on training data only. Keep real validation separate from simulation validation.

### Mask the repaired real data

Join `repairs.parquet` one-to-one on `index`, `episode_index` and `frame_index`. Fail on missing or duplicate matches. A modified target changed on any channel by more than 0.0001 degrees or gripper percentage points. An affected history contains a modified command in the preceding five steps.

1. Reject a start if `modified[t]` or `history_modified[t]` is true. Preserve the original timeline for history, including reset padding. Use the previous clean projected target as the command proxy and the initial measurement at reset.
2. Supervise the contiguous prefix of up to 30 actions ending **before** the next edit or episode boundary. Never resume supervision across an edit in the same chunk. Apply the same mask to offline metrics and loss. Average L1 across joints and valid offsets per start, then across starts.
3. If only frame 100 changed, a chunk starting at 98 supervises frames 98 and 99. Skip starts 100–105. Frame 106 is eligible again. This rule protects the explicit history window. Longer physical effects remain possible.

Before splitting or further exclusions, expect 8,444 eligible Lift starts and 22,834 Stack starts. Requiring all 30 targets to be clean leaves 6,491 and 18,074 respectively. Log retained starts, valid lengths and exclusions by domain, split and task. Use full clean windows as a sensitivity check if short chunks dominate.

## Stage 2 — Six matched runs on one GPU

Run M0 for both tasks, then M1, then M2. Each cell represents a separate policy. Use the current revision for all six runs.

| Run | Simulation / real per full batch | Lift | Stack |
|---|---:|---|---|
| M0 | 32 / 0 | A0 absolute | A1 absolute |
| M1 | 24 / 8 | A0 absolute | A1 absolute |
| M2 | 16 / 16 | A0 absolute | A1 absolute |

- Keep the [chunk recipe](chunk-bc.md) fixed. Use front and wrist RGB at 192 × 144 and joints at `t−5` and `t`, shared pretrained ResNet-18, width 192, six heads, three decoder layers and dropout 0.1. Predict 30 targets, execute five at 30 Hz. No ensemble, domain input, auxiliary labels or new corrections.
- Preserve the simulation sampler's equal mixture of uniform and phase-balanced weights. Sample uniformly from eligible real starts. Synchronize augmentation over time within each camera. Use the M0 batch schedule for every mix, replacing slots and carrying fractional quotas across partial batches. Record actual sample counts and optimizer steps.
- Start with training seed 42. Use AdamW, head/backbone learning rates 0.0003/0.00003, weight decay 0.0001, gradient norm limit 1, batch size 32 and two workers. Evaluate at epochs 1, 5, 10, 15 and 20. Stop on nonfinite loss. Compare matched budgets if any run ends early.

## Stage 3 — Four matched runs testing measured-state-relative prediction

| Run | Representation | Lift | Stack | Training data |
|---|---|---|---|---|
| R0 | `linear_absolute` | No previous command input | Full previous command input | Selected M0, M1 or M2 per task |
| R1 | `measured_relative` | No previous command input | Full previous command input | Identical to R0 per task |

Use the development outcomes in priority order, preferring less real data on an exact tie. Save that choice before R0. Compare R1 directly against R0 on paired resets and compare both against the selected bounded baseline. Repeat R0 and R1 at seeds 43 and 44 with the seed-42 data choice frozen. Keep the confirmation and reserved test blocks separate from this selection.

The hypothesis is that similar small corrections can be learned across different arm poses when the measured pose is added back directly. A zero arm output would request the current measured pose. During motion this could also slow the arm, so compare motion onset and timely pickup alongside action error.

Freeze one data recipe per task using the development rule below. Keep the same observations, previous-command conditioning, gripper head, sampling, training budget and execution. Compare two **linear arm heads** to isolate the reference from the existing absolute head's tanh. Let `N` be the existing affine joint normalization.

```text
R0   predicted normalized arm target[k] = output[k]
R1   predicted normalized arm target[k] = N(q_t)[arm] + output[k]
Both predicted normalized gripper[k]    = tanh(gripper_output[k])
```

Train both using the same masked L1 on decoded normalized targets before clipping. R1 learns the movement from the measured arm pose to each future command. Use the same `q_t` for the whole chunk, without future measurements or accumulated deltas. Keep the gripper absolute to preserve closing intent during contact. Compare R0 with the existing bounded absolute baseline to quantify the head change.

Decode to absolute proposals before queueing. Apply bounds and slew sequentially against each last issued command and update history every step. Give R1 an explicit checkpoint representation. Preserve the meaning of existing `relative` and `hybrid` checkpoints. Both currently anchor the arm to the previous command.

## Evaluation and decisions

- Before training, verify split isolation, repair masks, equal updates, deterministic sampling on resume, a one-demo fit and legacy checkpoint compatibility. For R1 test encode/decode round trips, actuator lag, obstructed grip, reset and fixed-reference queued execution. Run the simulator scorer tests. After M0 training, run expert-prefix handoffs from that control and label them separately.
- Select checkpoints on 20 resets starting at 600000. Rank Lift by grasped 5 cm clearance by step 300, then timely pickup and hold. Rank Stack by strict success by 390, then timely pickup and supported release. Break ties with lower held-out simulation command error. Retain the pickup and full-task checkpoints for diagnosis.
- Compare selected checkpoints on the same 100 development resets starting at 610000. Report both tasks' contact, grasp and continuous 2 cm pickup for 0.5 s by step 300. Report Lift's three-second hold separately because operator demonstrations ended at height. Preserve strict Stack support, release, ≤5 mm centering and low motion for 0.5 s. Report offset, dwell and grip loss even on failures.
- Report separate held-out errors per domain, clipping, motion onset, stalls and grip discrepancy. Promote a mix only if it improves the task ranking over M0. If results tie, retain the simpler data recipe. Repeat the leading comparison with training seeds 43 and 44, keeping splits fixed. Report paired differences and 95% intervals. Confirm on 620000–620099 and reserve 700000–700099 until the configuration is frozen. Only hardware trials can establish physical improvement.

## Local implementation checks on 14 December

| Real split | Episodes | Eligible starts | Full 30-step chunks | Supervised offsets |
|---|---:|---:|---:|---:|
| Lift train | 40 | 6,839 | 5,263 | 181,419 |
| Lift validation | 10 | 1,605 | 1,228 | 42,375 |
| Stack train | 80 | 18,000 | 14,148 | 481,528 |
| Stack validation | 20 | 4,834 | 3,926 | 131,310 |

The training-only timing check correlates changes in target and measured position at lags 0–6 on the same clean eight-frame windows. Peak lags in console joint order were `[3,3,4,3,3,3]` for Lift (6,452 windows) and `[3,4,3,3,3,3]` for Stack (17,040 windows). Peak correlations ranged from 0.82 to 0.98. This is consistent with follower lag, though timestamp offsets may also contribute. Keep each action paired with its recorded observation.

The reduced R1 fit used 16 windows from a single simulation demonstration per task and 150 optimizer updates. Normalized masked L1 fell from 0.395 to 0.043 for Lift and 0.500 to 0.040 for Stack. The visual backbone was frozen during this check.

Separate one-epoch CPU integration checks used 32 × 32 images, width 48, one decoder layer, 30 predictions, five-action execution and a 25% real quota. Each used a single simulation training episode and a single simulation validation episode, with the full real splits above. Lift R1 processed 228 simulation and 75 real starts over 10 updates. Stack R0 processed 158 and 52 over seven updates. Both resumed without repeating a completed epoch. All 33,817 front/wrist pairs decoded. Each saved actor ran for a 12-step simulator check on seed 610000 and timed out at that shortened limit. These runs exercise the pipeline and cannot rank the policies.

The [VM launcher](../scripts/run_mixed_bc_vm.sh) records the full study separately. Add GPU outcomes to the register after each stage.
