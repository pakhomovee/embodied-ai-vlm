# SO-101 DAgger training specification

**Completed evaluations through round 59 · 30 December 2026**

[Round scores](#canonical-evaluation-results) · [Round budgets](outputs/DAgger-canonical.md) · [Training source](trainer) · [Archived comparison](outputs/DAgger-uncapped.md)

The released [round 16 actor](https://huggingface.co/StanleyYang/so101-multitask-dagger-motor-history/tree/round-16) scored **5/5 Lift, 3/3 Stack and 3/3 Sort**. Round 48 also reached 11/11. The same 11 simulation starts were reused throughout training. They do not measure success on unseen starts or the TA robot. See the [executable recipe](README.md) and [case-level results](reports/episodes.csv).

## Decision

**Restore the original expert’s gradual motion. Keep the student free to compensate for motor bias and delay.** The expert defines the desired trajectory. The learner predicts the command that can produce that trajectory after the sampled execution error.

| Component | Arm command rule |
|---|---|
| Expert during collection and replay | Limit each nominal step in both follower and reported coordinates. The per-joint limits are 3°, 4°, 4°, 3° and 3° at 30 Hz. |
| Student during collection and evaluation | Keep absolute travel limits. Allow changes of any size within them. Record the actual acknowledged student command in history. |
| Student loss | Align by delay, subtract the episode bias, then project onto absolute limits. Apply no rate limit or penalty for changing the command. |
| Simulator and gripper | Retain joint stops, servo dynamics, contact physics and the training gripper controller during both rollout and evaluation. |

For example, from 0° an expert shoulder-lift target of +2.896° respects the 4° step limit. With −4.837° bias the student needs to issue +7.733°. That prediction earns zero arm error for the joint. The [one- and two-arm tests](trainer/tests/uncapped.py) check the direction of the gradient on both sides of this solution.

The [historical expert benchmark](archive/expert-benchmark.md) used the original motion limits. On fresh mixed seeds it scored 120/120 for each task clean and 104/120 Lift, 120/120 Stack and 120/120 Sort under ±3° perturbations. That protocol had a 45-second clock and a three-second Lift hold. The new training disturbances and the short policy evaluation differ from that benchmark.

## Round 10 restart

1. Restore actor 0, its trained motor gate, AdamW state and CPU and CUDA random states from **round 9 at update 8,016**. The checkpoint SHA-256 is `a2c90bffc57636b9a7c8c7f8c7f5cc9bdb9efde073f3fd0d08aa655b3bc73994`. Leave the 108,000 original windows from rounds 1–9 unchanged. Their expert already used the desired limits.
2. Reuse the **603 student episodes and 12,000 selected decisions** collected by that frozen actor with the student limit already removed. Keep the RGB, observations, commands, histories, motor draws, calibration, auxiliary state labels and outcomes. Store the replacements separately on the secondary drive.
3. [Replay from reset](trainer/scripts/relabel.py) and match the recorded commands and measured joints at every tick. At each selected decision, fork the contact state, preserve the pending arm commands and run the restored expert in closed loop for up to 30 ticks. Regenerate arm targets, jaw labels, validity masks, phases and recovery tags. Clipping a saved waypoint would leave later labels tied to the wrong physics.
4. [Verify the labels](trainer/tests/verify_relabel.py) and resume at **training block 0 of round 10**. Recompute priority weights from the student outcome, refreshed recovery tags and current prediction errors. Exclude every earlier round 10 optimizer update, draw trace and checkpoint. Train for 1,266 updates to reach 9,282.
5. Evaluate the corrected checkpoint on the same 11 starts in the latest simulator. Collect round 11 onward from the corrected branch only. Continue until stopped, subject to the storage guard.

**Selection caveat.** The previous expert influenced which decisions survived the original shortlist. The collector discarded unselected candidate frames during [finalization](trainer/src/so101/expert/refined_sampling.py#L278). This comparison holds the selected student states fixed. A fresh collection with the corrected expert could select different states. Old selection metadata is kept only to document that choice.

### Round 10 verification

The [relabeling pass](reports/training/relabel-0010.json) reproduced the recorded student commands and measured arm positions over **438,459 ticks in 603 episodes**. All 12,000 decisions kept their original inputs. The third column counts decisions where any nominal expert arm target changed by more than 1° on a shared valid tick after the pending commands. The last column counts jumps over 90° from the previous student command to the first usable bias-compensated target.

| Task | Decisions retained | Arm target changed by over 1° | Jumps over 90°, before → after |
|---|---:|---:|---:|
| Lift | 4,000 | 2,722 | 590 → 0 |
| Stack | 4,000 | 2 | 0 → 0 |
| Sort | 4,000 | 0 | 0 → 0 |

The [independent check](reports/training/verified-0010.json) matched the first usable wrist target and branch length from the original expert replay in all 590 Lift cases. Across tasks, 31 windows ended before the delayed arm could act. They contribute zero arm loss. Among the remaining windows, **9,076 individual first joint commands** still need to exceed the former reported-angle step limit to compensate. Feeding the independently computed feasible commands through the training loss gave a maximum normalized error of 5.02 × 10⁻⁸.

Before each round trains, the [teacher check](trainer/scripts/domains.py#L10) verifies both expert step limits to 0.001° using the queued commands as anchors where applicable. [Round 10 passed all 12,000 decisions](reports/training/domains-0010.json). These checks establish label and loss consistency. Policy performance is measured separately.

The [first training block](reports/training/train-0010-block-0.json) saved update 8,269 with the round 9 checkpoint as its parent. All 2,400 guaranteed sample IDs and 11,392 historical sample IDs matched the archived block in order. Recomputing priorities changed 960 of the 2,400 prioritized draws.

## Training design

### Lineage and data budget

The original initialization used actor 0 of the round-82 multitask checkpoint. A zero gate on the added motor encoder preserved the initial outputs. There is one model on the RTX 4090 Laptop GPU, with no ensemble or external correction. The branch reads parent replay only for rounds 1–9. From round 10 onward it reads its own data. The parent run and its later checkpoints stay intact.

1. For each new collection from round 11 onward, freeze the previous checkpoint. In the original simulator, collect five blocks of 800 decisions per task for Lift, Stack and Sort. Each block starts with 40 seeds per task and targets 20 decisions per seed. Short episodes are topped up under the same task and motor condition.
2. Select up to 48 candidate decisions per episode, balancing time, task phases, recoveries, stalls and disagreement. Reconstruct the student prefix and branch the simulator to query a closed-loop expert for up to 30 ticks. Retain **12,000 distinct windows** per round. Disagreement scoring bounds the influence of outliers and includes the first five ticks even when some are already queued. This affects selection only.
3. Train once on every new window and take another 12,000 prioritized draws. Failures and recovery tags increase sampling weight. The second pass also favors high current arm and jaw losses. Interleave historical draws by age. Groups of 2, 4, 8 and successively twice as many prior rounds share 24,000 draws per full group. Partial groups are prorated and rounded to whole batches.
4. Save a resumable checkpoint after each block. Evaluate every completed round on the fixed latest-simulator cases. Collection for the next round may overlap evaluation using the same frozen actor.

| Round 10 source | Training draws |
|---|---:|
| New guaranteed pass + prioritized pass | 12,000 + 12,000 |
| Parent rounds 9 and 8 | 12,000 each |
| Parent rounds 7 through 4 | 6,000 each |
| Parent rounds 3 through 1 | 3,008 each |
| Total | **81,024** across 1,266 updates of 64 |

Historical replay accounts for 70.4% of round 10 draws. The round 11 schedule has 24,000 fresh draws plus 59,968 replay draws, including 12,000 from round 10. See [source routing](trainer/scripts/common.py#L15), [collection](trainer/scripts/collect.py), [replay quotas](trainer/src/so101/trainer/replay_schedule.py#L71) and [learner](trainer/scripts/learner.py#L84).

### Observations and actions

The [policy](trainer/src/so101/policy/multitask.py) sees the task ID and four observations at ticks t−15, t−10, t−5 and t. Each includes front and active wrist RGB at 192 × 144, six measured joint values per arm, and the previous close bit. It computes joint differences. A shared ResNet-18 through layer 3 feeds a width-192 transformer with six attention heads, two encoder layers and three decoder layers.

Each arm also has 16 causal pairs of five issued targets and the following five measured positions, with validity bits. A shared GRU encodes commands, tracking errors and differences into 64 units. A gated projection adds the result to the latest state token. The actor receives no ground-truth motor parameters. It predicts 30 steps per arm, decoding residuals around the latest measured state into five absolute targets plus a close logit. At 30 Hz it executes five ticks before replanning.

### Training simulator and motor perturbations

Collection keeps the original simulator with the moderate `sim2real_only` profile. This includes native variation in physics, camera appearance and placement, sensing and calibration, with eligible mount and home-pose variation. Clean refers only to the extra [execution model](trainer/src/so101/trainer/motor.py). The built-in queue is disabled to avoid applying latency twice.

| Added condition | Fresh windows per task | Delay in ticks | Fixed per-joint bias | Jitter in degrees |
|---|---:|---|---|---|
| Clean | 1,200 | 0 | 0 | 0 |
| Moderate | 2,000 | uniform integer 0–4 | uniform ±5° | independent Gaussian, SD 0.1 |
| Stress | 800 | uniform integer 0–4 | uniform ±[3, 10, 8, 3, 6]° | stationary AR(1), correlation 0.8, SD [1.5, 5, 5, 3, 5] |

Joint order is shoulder pan, shoulder lift, elbow flex, wrist flex and wrist roll. Round 1 used ±5° for the stress shoulder lift bias. Each episode has one delay shared by the arms, independent joint biases and no monotonic drift. Native calibration maps a reported command u to follower degrees by A(u) = a·u + o. The [student rollout](trainer/src/so101/trainer/parallel.py#L145) bounds the issued command by absolute limits. The servo receives the delayed issued command plus bias and jitter, clipped to drive limits. Physics determines measured position. The gripper acts immediately through its own controller.

### Expert and loss

Both the [online expert reference and the branched teacher](trainer/src/so101/trainer/parallel.py#L227) use the original [follower adapter](trainer/src/so101/actuator/targets.py#L32) and [reported-angle adapter](trainer/src/so101/data/expert_bc.py#L110). For nominal per-joint rate r and positive gain a, the effective step bound in follower degrees is min(r, a·r).

The expert starts from the last acknowledged student command and the student's actual simulator state. For the first d ticks it must let already scheduled arm commands execute. Each pending target becomes the next anchor after projection to legal absolute bounds. Its jaw can act immediately. It then follows clean desired arm targets under the simulator physics. The extra execution disturbance is applied to student rollouts. The learner compensates for its predictable part using privileged training metadata.

For student action index k, the arm objective uses the valid expert label at k+d. In follower degrees the calculation is

~~~text
desired[k]  = A(saved_expert[k+d])
required[k] = clip(desired[k] − episode_bias, absolute_lower, absolute_upper)
error[k]    = mean(abs(A(prediction[k]) − required[k]) / joint_half_range)
~~~

The absolute interval intersects nominal follower bounds, calibrated reported bounds and drive bounds. Nominal limits in degrees are [−109.99, −100, −96.82, −94.99, −157.20] to [109.99, 100, 96.82, 94.99, 162.78]. There is no previous-command constraint or change penalty in the [arm loss](trainer/src/so101/policy/multitask.py#L163). The [student rollout adapter](trainer/src/so101/data/expert_bc.py#L123) and [evaluation wrapper](trainer/scripts/validate_physical.py) both bypass the expert’s arm step limits.

Arm weights are 4 for steps 0–4, 2 for 5–9 and 1 thereafter, normalized over valid ticks. Windows without a valid arrival contribute zero arm loss. Jaw binary cross-entropy uses the original unshifted mask. The objective weights arm L1, jaw classification, visible image location, grasp classification, bias estimation and delay classification by 1, 0.05, 0.10, 0.05, 0.05 and 0.05 respectively. Bias and delay supervision begins after five valid history pairs. Fresh jitter is excluded from the target.

AdamW uses learning rates 1e−6 for the backbone, 1e−5 for the main network and 1e−4 for the motor module, with weight decay 1e−4, BF16 autocast and gradient norm clipping at 1.

## Evaluation protocol

**Round 0 is checkpoint 82, actor 0 alone.** The [reference run](reports/evaluation/eval-physical-0000.json) scored **2/11**, succeeding on Lift 13 and 28. The [evaluator](trainer/scripts/validate_physical.py) executes the original actor at round 0 and checks the zero-gated initialization against it on every plan. All 370,980 output values matched exactly across the 11 starts. The saved joint trajectories and commands also matched the reference run exactly.

Subsequent rounds use the single trained actor with its 16-tick command and feedback history. The episode seed is 9,000,000. There is no ensemble or external motor correction.

The [canonical protocol](trainer/scripts/protocol.py) is `follower-calibrated-v1`. Use these settings for every checkpoint, including those trained before the fork.

- Pass follower readings and commanded targets directly. Zero the extra MT-06 B offsets for observations, outputs and history. Keep the simulator’s calibrated joint geometry and physical servo response.
- Decode each close bit with the [training CalibratedGripper](trainer/src/so101/actuator/gripper.py). The open and closed targets are 48% and 10% of mechanical travel. Move up to 10 percentage points per tick using each drive’s jaw limits. Preserve the absolute joint limits. Apply no arm step cap.
- Use simulator commit `256cc90f64cde6bc86ef34b2b0f1ac2162949dc4`, station 8490, fitted wrist cameras and `ta-rgb-v1`. Execute five actions per plan at 30 Hz. Preserve the recorded starts and native success criteria.

| Task | Recorded starts | Time allowed |
|---|---|---:|
| Lift | 0, 13, 16, 28, 35 | 300 ticks · 10 s |
| Stack | 22, 37, 75 | 390 ticks · 13 s |
| Sort | 4, 36, 93 | 1,350 ticks · 45 s |

These 11 repeated starts measure progress in simulation. Lift succeeds at 5 cm in evaluation. Collection requires a [three-second stable hold](trainer/configs/lift_hold_env.yaml), so a successful evaluation may end before late recovery. The previous round 9 result of 6/11 used fixed B offsets and BinaryGripper. [Earlier scores](outputs/DAgger-capped-expert.md) and the [interface audit](outputs/DAgger-training-audit.md) are historical comparisons only.

## Canonical evaluation results

Rounds 1–9 follow the parent through the exact round 9 fork. Round 10 onward uses the corrected expert branch. Later parent checkpoints and the branch with both caps removed are excluded. The [results writer](trainer/scripts/results.py) assembles the table from complete, verified 11-episode reports. Each round links to its report. The [round table](outputs/DAgger-canonical.md) also lists the training budget. [Checkpoint hashes](reports/rounds.csv) are available for every round.

<!-- canonical-eval:begin -->
| Round | Lift | Stack | Sort | Total |
|---|---:|---:|---:|---:|
| [0 · checkpoint 82 actor 0](reports/evaluation/eval-physical-0000.json) | 2/5 | 0/3 | 0/3 | **2/11** |
| [1](reports/evaluation/eval-physical-0001.json) | 5/5 | 0/3 | 0/3 | **5/11** |
| [2](reports/evaluation/eval-physical-0002.json) | 5/5 | 0/3 | 2/3 | **7/11** |
| [3](reports/evaluation/eval-physical-0003.json) | 5/5 | 2/3 | 0/3 | **7/11** |
| [4](reports/evaluation/eval-physical-0004.json) | 5/5 | 1/3 | 0/3 | **6/11** |
| [5](reports/evaluation/eval-physical-0005.json) | 5/5 | 1/3 | 0/3 | **6/11** |
| [6](reports/evaluation/eval-physical-0006.json) | 5/5 | 0/3 | 0/3 | **5/11** |
| [7](reports/evaluation/eval-physical-0007.json) | 4/5 | 1/3 | 0/3 | **5/11** |
| [8](reports/evaluation/eval-physical-0008.json) | 5/5 | 2/3 | 0/3 | **7/11** |
| [9 · fork](reports/evaluation/eval-physical-0009.json) | 5/5 | 3/3 | 0/3 | **8/11** |
| [10](reports/evaluation/eval-physical-0010.json) | 5/5 | 3/3 | 0/3 | **8/11** |
| [11](reports/evaluation/eval-physical-0011.json) | 5/5 | 2/3 | 0/3 | **7/11** |
| [12](reports/evaluation/eval-physical-0012.json) | 5/5 | 3/3 | 1/3 | **9/11** |
| [13](reports/evaluation/eval-physical-0013.json) | 5/5 | 3/3 | 1/3 | **9/11** |
| [14](reports/evaluation/eval-physical-0014.json) | 5/5 | 2/3 | 1/3 | **8/11** |
| [15](reports/evaluation/eval-physical-0015.json) | 5/5 | 3/3 | 2/3 | **10/11** |
| [16](reports/evaluation/eval-physical-0016.json) | 5/5 | 3/3 | 3/3 | **11/11** |
| [17](reports/evaluation/eval-physical-0017.json) | 4/5 | 3/3 | 2/3 | **9/11** |
| [18](reports/evaluation/eval-physical-0018.json) | 5/5 | 3/3 | 2/3 | **10/11** |
| [19](reports/evaluation/eval-physical-0019.json) | 5/5 | 3/3 | 2/3 | **10/11** |
| [20](reports/evaluation/eval-physical-0020.json) | 4/5 | 2/3 | 2/3 | **8/11** |
| [21](reports/evaluation/eval-physical-0021.json) | 5/5 | 3/3 | 2/3 | **10/11** |
| [22](reports/evaluation/eval-physical-0022.json) | 5/5 | 3/3 | 2/3 | **10/11** |
| [23](reports/evaluation/eval-physical-0023.json) | 5/5 | 3/3 | 2/3 | **10/11** |
| [24](reports/evaluation/eval-physical-0024.json) | 5/5 | 3/3 | 1/3 | **9/11** |
| [25](reports/evaluation/eval-physical-0025.json) | 5/5 | 2/3 | 2/3 | **9/11** |
| [26](reports/evaluation/eval-physical-0026.json) | 5/5 | 3/3 | 2/3 | **10/11** |
| [27](reports/evaluation/eval-physical-0027.json) | 5/5 | 3/3 | 1/3 | **9/11** |
| [28](reports/evaluation/eval-physical-0028.json) | 5/5 | 3/3 | 2/3 | **10/11** |
| [29](reports/evaluation/eval-physical-0029.json) | 5/5 | 3/3 | 1/3 | **9/11** |
| [30](reports/evaluation/eval-physical-0030.json) | 5/5 | 2/3 | 1/3 | **8/11** |
| [31](reports/evaluation/eval-physical-0031.json) | 3/5 | 2/3 | 0/3 | **5/11** |
| [32](reports/evaluation/eval-physical-0032.json) | 5/5 | 3/3 | 1/3 | **9/11** |
| [33](reports/evaluation/eval-physical-0033.json) | 4/5 | 3/3 | 2/3 | **9/11** |
| [34](reports/evaluation/eval-physical-0034.json) | 5/5 | 3/3 | 0/3 | **8/11** |
| [35](reports/evaluation/eval-physical-0035.json) | 4/5 | 3/3 | 1/3 | **8/11** |
| [36](reports/evaluation/eval-physical-0036.json) | 4/5 | 2/3 | 1/3 | **7/11** |
| [37](reports/evaluation/eval-physical-0037.json) | 5/5 | 3/3 | 2/3 | **10/11** |
| [38](reports/evaluation/eval-physical-0038.json) | 5/5 | 3/3 | 1/3 | **9/11** |
| [39](reports/evaluation/eval-physical-0039.json) | 5/5 | 2/3 | 0/3 | **7/11** |
| [40](reports/evaluation/eval-physical-0040.json) | 5/5 | 3/3 | 1/3 | **9/11** |
| [41](reports/evaluation/eval-physical-0041.json) | 4/5 | 3/3 | 2/3 | **9/11** |
| [42](reports/evaluation/eval-physical-0042.json) | 5/5 | 3/3 | 0/3 | **8/11** |
| [43](reports/evaluation/eval-physical-0043.json) | 5/5 | 3/3 | 0/3 | **8/11** |
| [44](reports/evaluation/eval-physical-0044.json) | 4/5 | 3/3 | 2/3 | **9/11** |
| [45](reports/evaluation/eval-physical-0045.json) | 5/5 | 3/3 | 1/3 | **9/11** |
| [46](reports/evaluation/eval-physical-0046.json) | 5/5 | 3/3 | 2/3 | **10/11** |
| [47](reports/evaluation/eval-physical-0047.json) | 5/5 | 2/3 | 1/3 | **8/11** |
| [48](reports/evaluation/eval-physical-0048.json) | 5/5 | 3/3 | 3/3 | **11/11** |
| [49](reports/evaluation/eval-physical-0049.json) | 5/5 | 2/3 | 2/3 | **9/11** |
| [50](reports/evaluation/eval-physical-0050.json) | 5/5 | 3/3 | 2/3 | **10/11** |
| [51](reports/evaluation/eval-physical-0051.json) | 5/5 | 2/3 | 2/3 | **9/11** |
| [52](reports/evaluation/eval-physical-0052.json) | 4/5 | 2/3 | 1/3 | **7/11** |
| [53](reports/evaluation/eval-physical-0053.json) | 5/5 | 3/3 | 2/3 | **10/11** |
| [54](reports/evaluation/eval-physical-0054.json) | 5/5 | 3/3 | 2/3 | **10/11** |
| [55](reports/evaluation/eval-physical-0055.json) | 5/5 | 3/3 | 1/3 | **9/11** |
| [56](reports/evaluation/eval-physical-0056.json) | 5/5 | 3/3 | 1/3 | **9/11** |
| [57](reports/evaluation/eval-physical-0057.json) | 5/5 | 2/3 | 2/3 | **9/11** |
| [58](reports/evaluation/eval-physical-0058.json) | 4/5 | 3/3 | 1/3 | **8/11** |
| [59](reports/evaluation/eval-physical-0059.json) | 5/5 | 3/3 | 2/3 | **10/11** |
<!-- canonical-eval:end -->

## Run archive

Collection stopped partway through round 60. The last complete checkpoint, round 59, scored 10/11. Only rounds with complete training and evaluation records appear in the table. The [run manifest](provenance/canonical.json) records the original source digests, device configuration and lineage. [Training reports](reports/training), [evaluation reports](reports/evaluation) and [motor coverage](outputs/DAgger-canonical-coverage.md) accompany the [recipe](README.md). A new run writes to its own storage directory.

## Future study of motor history and randomization

**Proposed only.** Would the policy benefit from seeing how its recent commands were executed, and does that benefit depend on training with motor disturbances?

| Run | 16-tick motor history GRU | Added motor randomization |
|---|---|---|
| A · Full method | On | On |
| B · Randomization only | Off | On |
| C · Motor history only | On | Off |
| D · Neither addition | Off | Off |

Start all four runs independently from **checkpoint 82, actor 0** at round 0 and train each through **round 15**. Re-run A for this comparison because the current branch used a capped student through round 9 and relabeled round 10.

- **Motor history.** With the GRU on, initialize its gate at zero. With it off, omit the motor encoder and its command and feedback input. Keep the original four observations, measured joint positions and previous close bits in all runs. Verify identical round 0 predictions.
- **Motor randomization.** A and B use the [motor perturbation schedule](#training-simulator-and-motor-perturbations). C and D set added delay, bias and jitter to zero during collection and in the training metadata. Use the [same loss](#expert-and-loss) throughout. At zero delay and bias the target reduces to the same-tick expert command within absolute limits.
- **Controls.** Use the original simulator with moderate native randomization, including calibration, in every run. From round 1 keep the expert step limits, remove the student step cap and preserve absolute joint limits. Match base seeds, optimizer settings and [training budgets](#lineage-and-data-budget). Each run collects its own 12,000 fresh windows per round and replays only its own earlier rounds. Use one actor and no external correction.

Evaluate rounds 0–15 on the [same 11 starts](#evaluation-protocol). Keep each run’s results separate from the canonical table. Compare round 15 totals and per-task scores, with the learning curves as context. A − B and C − D measure the gain from motor history with and without added disturbances. A − C and B − D measure the gain from randomization. The difference (A − B) − (C − D) estimates how much the two changes interact. Treat these fixed-start results as exploratory.

## Archived audit of the branch with both limits removed

The preserved branch `SO101-single82-uncapped-r9` used the original capped expert for rounds 1–9 and removed both limits from round 10. It stopped after saving round 11, during evaluation and round 12 collection. In this audit, “old expert” means the original rate-limited expert restored for the active run. “New expert” means the uncapped expert on the archived branch.

| Question | Verified behavior |
|---|---|
| Are old expert signals uncapped? | **No.** Both the follower and reported-angle adapters constrained the expert before the collector saved its output. The loader uses those values unchanged. |
| Can a replay sample teach a larger compensation now? | **Yes.** The new loss applies delay and bias compensation to the saved goal without limiting command changes. The adapted motion is the intended expert target. |
| Are new samples uncapped? | **Yes for the five arm joints at the command interface.** Absolute limits, gripper control, servo physics and the expert's own phase speeds remain active. |
| Do the new targets always teach the intended motion? | **No.** A late Lift recovery can command almost the full wrist range at once. Some saved continuations end in a fall and still receive positive imitation weight. |

### Lift recovery needs a trajectory

Once the object is grasped and the gripper has built pressure, the [Lift planner](archive/uncapped/src/so101/expert/lift.py#L305) can switch at 8 seconds to [an upright pose](archive/uncapped/src/so101/expert/lift.py#L345). It sets `speed = None` and directly requests the opposite wrist stop. The old adapter advanced the wrist gradually. The new adapter issues the waypoint immediately. The expert sees the episode clock. The policy has no explicit elapsed-time input.

Across **4,000 fresh Lift windows** in round 10, 590 from 124 episodes requested over 90° between the previous issued command and the first valid, bias-compensated target. All 590 involved wrist flex at or after tick 240 at command arrival. The largest difference was 187.62°. Across all 12,000 sampled decision boundaries in round 10, the student's largest issued change was 38.95°. Both measurements are command changes in follower degrees. Actual joint motion depends on the servo and physics.

I replayed each of the 590 states twice from the recorded student prefix with the same pending motor commands. The only change was the expert's arm limit adapters. Each branch ran for up to 30 ticks or until termination. The new branch reproduced the saved labels, phases and masks exactly.

| Outcome on those same 590 branches | Old expert | New expert |
|---|---:|---:|
| Simulator recorded a fall | 0 | 208 |
| Grasp detected on the last valid tick | 589 | 292 |
| Reached task success within the short branch | 2 | 0 |

The 208 falls came from 53 source episodes, including 72 falls with the added motor disturbances turned off. These selected, sometimes overlapping windows measure a failure mode of the teacher. The policy has a separate evaluation below. The simulator's [fall condition](trainer/src/so101/simulator/lift_env.py#L109) requires the object to descend below the table thickness.

For example, at seed `102000008`, tick 240, the prior wrist target was +87.85°. With zero added delay, bias or jitter, the old expert requested +84.94° and kept the grasp. The new expert requested −92.63° and the cube fell by tick 28 of the branch.

Priority sampling increased the 590 windows from **14.8% of distinct fresh Lift windows to 2,157/8,000 draws (27.0%)**. Falling branches alone contributed 932/8,000 fresh Lift draws (11.7%). The sampler tracks the student's outcome and disagreement. It has no veto on imitating a failed teacher continuation.

**Round 11 follow-up.** The next 12,000 fresh samples came from the round 10 policy. [104 of 4,000 Lift windows](audit/large-11.csv) from 34 episodes still requested a wrist change over 90°. All began with a grasp. In [paired replays](audit/lift-followup-11.csv), the new expert triggered 27 falls and held the cube on the final tick in 67 cases. The old expert triggered zero falls and held the cube in 103 cases. The states changed across rounds. Fewer large jumps in this batch do not establish that the expert improved.

### Why rounds 1–9 can be reused

The [old follower adapter](archive/parent/src/so101/actuator/targets.py#L32) limited changes to [3, 4, 4, 3, 3]° per tick. The [old calibration adapter](archive/parent/src/so101/data/expert_bc.py#L110) also enforced the corresponding reported-angle bounds. The [collector](archive/uncapped/src/so101/trainer/parallel.py#L227) saves the adapted command converted to reported coordinates. [Finalization](trainer/src/so101/expert/refined_sampling.py#L278) and [loading](trainer/src/so101/trainer/multitask.py#L187) copy these labels. The pre-limit request is absent.

| Full buffer scan, 0.001° tolerance | Parent rounds 1–9 | New round 10 |
|---|---:|---:|
| Distinct windows | 108,000 | 12,000 |
| Windows with a supervised expert step exceeding an old bound | 0 | 2,756 |
| Windows touching an old bound at least once | 21,789 | 363 |
| Draws used in round 10, including repeats | 57,024 | 24,000 |
| Windows ending before the delayed arm can act | 124 | 31 |

The scan used the teacher's previous target or pending command as its step reference. A boundary hit alone cannot prove clipping. To measure the actual difference I also ran **both expert versions on the same states** in 135 complete 20-window episodes, balanced across task and motor condition. Each version exactly reproduced its own saved arm and jaw targets, masks and phases. The counts below use a difference over 1° on at least one joint after delay, bias and absolute bounds, over shared valid ticks.

| Recorded states | First usable target differs | Any usable target differs | Lift / Stack / Sort windows differing anywhere |
|---|---:|---:|---:|
| 1,620 parent windows | 239 / 1,619 | 322 / 1,620 | 320 / 540 · 2 / 540 · 0 / 540 |
| 1,080 new windows | 180 / 1,078 | 242 / 1,080 | 242 / 360 · 0 / 360 · 0 / 360 |

These are diagnostic samples with equal representation of clean, moderate and stress conditions. They do not estimate the replay-wide fraction. Some continuations also changed jaw labels or termination masks. Round 10 actually drew the parent example at round 4, seed `100804023`, tick 450. Its stored first wrist target was +90.94° while the uncapped expert requested −92.63° in the same state.

### Does removing the student cap help compensation?

**Yes.** Holding round 10's states and new labels fixed, the former student rate limit would leave 14,206 of 79,805 first valid joint targets unreachable (17.8%). With absolute limits alone, 2,240 remain unreachable (2.8%). This [calculation](audit/arm-commands-0010.json) checks whether the desired servo target can be commanded after bias, excluding random jitter. Reaching a target physically within one tick is a separate question.

In round 10, 9,153 student joint commands at sampled decision boundaries exceeded the former reported-angle bounds. Of the 2,756 new windows exceeding an old expert bound, 2,743 were Lift, 13 Stack and zero Sort.

The [full scan](audit/scan-10.csv) checked the 120,000 windows against their source checkpoints and file hashes, matched all 81,024 training draws, reconstructed scheduled motor commands, and checked causal histories, calibration, absolute bounds, valid masks and binary jaw labels. Independently computing feasible commands in double precision and passing them through the production arm loss gave a maximum normalized L1 of 4.981 × 10⁻⁸. This checks the loss implementation. It cannot establish the quality of the expert's goal.

### Archived policy evaluations

The [evaluation](archive/uncapped/scripts/validate_physical.py) uses station 8490, fitted wrist cameras, `ta-rgb-v1` and physical servos in simulator commit `256cc90f64cde6bc86ef34b2b0f1ac2162949dc4`. At 30 Hz, Lift starts 0, 13, 16, 28 and 35 get 10 seconds, Stack starts 22, 37 and 75 get 13 seconds, and Sort starts 4, 36 and 93 get 45 seconds.

| Checkpoint and command interface | Lift | Stack | Sort | Total |
|---|---:|---:|---:|---:|
| Round 9, prior capped evaluation | 5/5 | 2/3 | 0/3 | 7/11 |
| Round 9, same weights uncapped | 5/5 | 1/3 | 0/3 | 6/11 |
| Round 10, both limits removed | 5/5 | 0/3 | 0/3 | 5/11 |

Only Stack 75 changed success status between the two uncapped runs. All ten successful Lift trials ended before tick 240. The small test never exercised the late Lift recovery. It cannot establish the cause of the Stack change or predict real-robot performance.

[Motor coverage](outputs/DAgger-uncapped-coverage.md) compares the 95th percentile of absolute bias, tracking residual and residual change for each task and joint. The residual pairs a measurement with the command four ticks earlier. Bias is its median per episode and arm. Round 10 stress rollouts covered all 45 comparisons against each uncapped evaluation. They reached the desired 2× margin in 41/45 against round 9 and 38/45 against round 10. The smallest margin against round 10 was 1.13× for Lift shoulder-lift residual change. Pooling all conditions covered 44/45 in each comparison. The randomization does not guarantee 2× coverage or reproduce the full servo dynamics.


### Archived audit evidence

The [selection run](provenance/selection.json) used source snapshot `9c0979dee7169976`. Its round 9 and round 10 checkpoint SHA-256 prefixes are `a2c90bffc576` and `86e88f63ab96`. Only its round 10 student rollouts enter the corrected branch. See the [historical scores](outputs/DAgger-uncapped.md), [paired teacher queries](audit/replayed.csv), [large targets](audit/large-10.csv) and [paired grasp outcomes](audit/lift-followup.csv). Regenerating these diagnostics requires the original replay buffers.
