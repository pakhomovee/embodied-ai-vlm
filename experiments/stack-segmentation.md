# Stable Stack placements and shared pickup training

**14 December 2026 · D5–D7 · Simulation only**

A demonstrator can finish a stable stack, take it apart to meet a 5 mm centering target, then repeat the task. Training on the whole sequence may teach the actor to undo a useful placement. D5 changes where supervision ends. D6 recovers additional attempts that can be replayed independently. D7 tests whether learning acquisition across both tasks helps.

[Run on the GPU VM](../wiki/training/runbook.md#stable-placements-and-shared-pickup) · [Parent worksheet](records/stack-segments.csv) · [Release checks](records/stack-release-holds.csv) · [Reconstruction log](records/stack-reconstruction.csv) · [D0–D4 controls](demonstration-recovery.md)

## Video and physics audit

We reviewed front and wrist footage of Stack 7, 16, 26, 31, 41 and 54 alongside diagnostics. The distinction between a second attempt and a small adjustment matters.

- In original 16 the first stable placement ends at 9.50 s with a maximum offset of 6.40 mm. The operator removes the cube. Both cubes are back on the table before the next candidate at 18.53 s. The second placement ends at 24.17 s within 3.77 mm. Original 54 also contains a fresh attempt.
- In 7 the operator waits and nudges the cube. In 41 the operator regrips without returning both cubes to a settled table. Neither continuation starts a new example.
- Three leader timeouts (13, 26 and 32) contain a stable placement in the recorded samples. The three aborted recordings yielded none. The scripted reference is excluded.

The [worksheet](records/stack-segments.csv) uses one row per successful or qualifying timed-out parent. Indices start at zero. Stops are exclusive. RGB and joints at index t precede action t. The diagnostic at t follows it. Never transfer an index across the original recording, adapter replay and timed BC trajectory, even when the parent is the same.

| Evidence | First released stable placement | What it tells us |
|---|---|---|
| 50 original successes, sampled at 30 Hz | 29 above 5 mm, including 23 of 40 training and 6 of 10 validation | A half-second run of 15 recorded samples is a candidate. It can miss interruptions between samples. |
| Original controls replayed through today's limiter, 240 Hz | 20 with support and stability, 18 within 10 mm, 5 within 5 mm | Later motion can change the answer. Counting any qualifying dwell gives 20, 19 and 9 respectively. |
| 50 timed BC replays, 240 Hz | All within 10 mm, 41 within 5 mm | All 50 eventually passed the strict task. Seven training and two validation trajectories had an earlier stable off-center placement. |

Original replays allowed up to 30 additional requests of the final target within the recording budget. Without settling, seven completed strictly. Parents 18 and 39 needed three more commands. No complete original replay reproduced both attempts for the six successful parents with a second candidate. This is why D6 regenerates observations and checks every proposed clip.

The [Stack scorer](../src/so101/simulator/stack_env.py) requires a previous red grasp, release from the arms, red supported above green, green supported by the table, low linear and angular speeds and a horizontal center offset ≤5 mm for 120 consecutive ticks at 240 Hz. For the training audit we first found the earliest dwell satisfying the contact, height and motion conditions. We kept it if the **maximum** offset throughout those 120 ticks was ≤10 mm. This covers the largest timed first dwell (9.42 mm). All nine early off-center timed placements stayed released, supported and stable when we held their last targets for another 240 ticks. This extra second tests stability and supplies no labels. The threshold is exploratory. The development score still uses 5 mm.

## Training comparisons

| Run | Training data | Initialization | Compare against |
|---|---|---|---|
| D5 Stack | All 40 timed training parents through the first qualifying placement | Standard ImageNet backbone | D1 Stack for the effect of ending early and resampling the release |
| D6 Stack | D5 plus individually verified clips | Same as D5 | D5 for the effect of reconstructed attempts at equal updates |
| D7 Stack | Same as D6 | Shared acquisition model | D6 for the effect of pretraining |
| D7 Lift | All 31 D1 Lift training parents | Same shared model | D1 Lift for the effect of pretraining |

D5 and D6 change Stack placement labels only. Repeating Lift under either name would duplicate D1. The launcher leaves the original mixed and D0–D4 studies in place. All four runs keep split seed 42, training seed 42, full original validation trajectories (10 Stack, 9 Lift), and the same autonomous evaluation blocks. There is no mixing with the unrestricted Stack release or real data.

### D5 · Stop at first stable placement

The [sampler](../src/so101/data/segments.py) reads the audited timed stops for the checksum-verified BC release. Seven training clips lose 777 commands, leaving **10,730 of 11,507** eligible starts. The 110 commands after qualifying placements in two validation recordings remain in validation.

| Parent seed | Maximum offset, mm | Stop | Commands removed |
|---:|---:|---:|---:|
| 6 | 8.03 | 305 | 72 |
| 7 | 6.84 | 214 | 140 |
| 20 | 6.29 | 260 | 39 |
| 29 | 5.10 | 155 | 88 |
| 31 | 6.53 | 189 | 184 |
| 41 | 9.42 | 187 | 192 |
| 43 | 5.93 | 314 | 62 |

Keep D1's successful-grasp phases and the equal mixture of uniform and phase-balanced sampling. On shortened episodes the final 30 retained commands after pickup count as release. D2's failed-action weights are absent. A start at 177 in parent 41 has exactly ten valid labels, through command 186. Future positions 187 onward contribute zero loss even though they exist in the source. Starts there also have zero sampling probability. Resample retained starts to preserve D1's batch sizes and update count.

### D6 · Reconstruct new attempts

The [builder](../scripts/prepare_bc_segments.py) checks the original simulation archive separately. It accepts candidate starts only from the training parents and three previously unused timeouts. Parent 23 and every other validation parent stay out. The original seed and parent remain attached to every segment, including rejected candidates for evaluation exclusions.

1. Find a new table setup before another grasp and stable placement. Both cubes must be still and released with bottoms within 1 mm of the table, green supported by the table and red off green for at least 15 control samples. Use the final such interval. A nudge or a regrasp on top of green cannot create a fresh start.
2. Initialize the new simulation five commands before the proposed start. Restore cube entity poses from the preceding diagnostic, measured joints from the pre-action observation and the preceding drive target. Set velocities to zero. This approximates a settled state. Test shifts of 0, 5, 10 and 15 commands in order within the same settled interval and keep the first verified reconstruction. Timeout prefixes begin at the recorded reset.
3. Replay through the deployment bounds and slew adapter. Require a fresh pickup (2 cm for 0.5 s), a qualifying first dwell and stable release. Allow up to 30 extra requests of the last target to settle before the dwell. If the task is still running after the dwell, hold the issued target for a further second or until strict success. Only commands through the dwell enter the clip.
4. Repeat with both cameras rendering. Reject divergence in states, issued actions or event details. Save the new pre-action views and joints, actual previous commands, hashes and rejection reasons. The first five replayed commands of each secondary clip serve as causal context only. Each clip has a separate end mask. No command connects a completed placement to a later table scene.

**Local Mac reconstruction** yielded six of nine candidates, adding 1,434 supervised commands. The second attempt in 16 passed after shifting five frames. The first attempt in 26, every attempted reset in 31 and the initial prefix of 32 failed to reproduce a stable stack. See the [complete log](records/stack-reconstruction.csv).

| Seed | Clip | Supervised commands | Maximum dwell offset, mm |
|---:|---|---:|---:|
| 13 | Timeout prefix | 470 | 6.23 |
| 16 | Second attempt | 166 | 3.98 |
| 26 | Second attempt from timeout | 182 | 7.34 |
| 33 | Second attempt | 230 | 4.85 |
| 50 | Second attempt | 228 | 6.07 |
| 54 | Second attempt | 158 | 1.77 |

This gives 46 training clips from 42 distinct parents. Supplementary starts are drawn uniformly with replacement in proportion to their eligible length. With the local data, 1,356 of 11,507 draws per epoch come from the new clips (1,434 of 12,164 eligible starts). The 470-command timeout prefix is longer than the 390-command evaluation budget. Check pickup timing alongside completion to detect any slowdown. The GPU VM rebuilds the clips. Its manifest determines the actual sample share. If no clip passes, preparation stops to avoid running D5 twice.

### D7 · Share only acquisition

The [pretrainer](../src/so101/trainer/acquisition.py) takes training prefixes from the two pinned BC collections before adding any reconstructed clips. End at the control command containing the first physics-confirmed pickup. Lift also stops at the 5 cm crossing if it happens earlier or there is no completed pickup dwell. This retains height-only demonstrations. It never labels a Stack transfer as a Lift hold. Only 16 of 40 original Stack training recordings showed a grasped 5 cm rise before first support. The human Lift recordings ended at height and the longer hold suffixes in the curated release come from simulator replay.

| Shared acquisition source | Training clips | Commands |
|---|---:|---:|
| Lift | 31 | 7,889 |
| Timed Stack | 40 | 6,529 |

Each pretraining batch contains 16 samples per task, with length-proportional clip sampling and uniform starts within the chosen clips. Five epochs of 128 updates give **640 additional updates**. Initialize both actors from this same command-free model and start fresh optimizers. Lift retains the 12 measured joint inputs. Stack adds six columns initialized to zero for the previous command, preserving the initial prediction exactly. These weights can adapt during fine-tuning. D7 has more total compute. An improvement alone cannot separate cross-task transfer from extra updates.

## Architecture, objective and evaluation

All models use front and right-wrist RGB at t−5 and t, resized to 192 × 144, with measured joints at both times. Fine-tuned Stack also sees the previous issued target. A shared ImageNet ResNet-18 and a three-layer transformer decoder (width 192, six heads) predict 30 absolute six-joint targets in parallel. Execute five at a time at 30 Hz through the existing joint and slew limits. The prompt selects the task checkpoint. Segment labels and simulator state stay out of the actor.

The loss averages absolute error on physical-range-normalized targets across six outputs, then valid offsets within each chunk, then sampled starts. Padding and excluded tails have zero weight. There is no additional reward, quality classifier or auxiliary loss. AdamW uses 0.0003 for the head and 0.00003 for the backbone. Fine-tuning runs 20 epochs, batch size 32 with short final batches, two workers and no early stopping. The matched schedule totals 7,291 updates per Stack job and 5,927 for Lift. The full pipeline has 28,440 optimizer updates including pretraining.

Use 20 selection seeds starting at 600000 at epochs 1, 5, 10, 15 and 20. Evaluate each selected checkpoint on 100 development seeds starting at 610000. This gives 800 autonomous episodes across the four runs. Rank Stack by strict success, pickup by 300 and supported release. Rank Lift by height by 300, pickup by 300 and three-second hold. Break ties with lower held-out issued-command error.

Read the **Stable ≤10 mm** diagnostic alongside strict success. It counts any complete 120-tick dwell within 10 mm in the rollout. A policy can reach this milestone then undo the placement. It never ends an episode or selects a checkpoint. If this rate improves alone, inspect centering and post-release behaviour before promotion. Look for gains in strict success and pickup on paired seeds. Use the original D1 reports as controls when available. Diagnostics over unaugmented original train and validation trajectories retain their full lengths for comparison. The run manifest records effective training lengths separately.

## Verification status

All 112 local tests passed, including the Stack physical transfer reference and headless browser checks. The local reconstruction, shared initialization, all four reduced CPU fits, checkpoint reload and dashboard ZIP export passed. The smoke runs used two epochs, a 48-wide one-layer decoder, batches of four and four training batches per epoch. A 12-command simulator check per checkpoint verified the evaluation and comparison paths. The export contained four runs and four reports with no reader warnings. **Full GPU performance is pending.** These short checks cannot measure task success. The [runbook](../wiki/training/runbook.md#stable-placements-and-shared-pickup) gives the runtime estimate, artifacts and resume procedure.
