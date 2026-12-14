# Failed attempts inside successful demonstrations

**14 December 2026 · Simulation · Lift and timed Stack**

The first grasp is often a poor guide to which commands to emphasize during training. In 12 of 31 Lift and 13 of 40 Stack training episodes, the grasp that led to the milestone began at least a second after the first grasp label. On those episodes the original sampler favors the earlier closure. D0–D4 test whether moving that emphasis helps autonomous pickup and completion.

[Episode audit](records/grasp-attempts.csv) · [Detector and sampler](../src/so101/data/attempts.py) · [GPU instructions](../wiki/training/runbook.md#demonstration-recovery-study) · [Collection provenance](demonstrations.md)

The [D5–D7 follow-up](stack-segmentation.md) tests an alternative interpretation of the end of a Stack demonstration. It separates a stable released placement from subsequent removal, and verifies later table attempts independently. These comparisons preserve the D0–D4 definitions.

## What we measured

We used the pinned `lerobot-v3-bc-v1/sim` release with split seed 42. The split includes the ten rejected Lift parents before filtering. The audit covers all 40 retained Lift and 50 timed Stack episodes. The unrestricted Stack collection shares parents and is excluded. We kept the original demonstration files and all validation assignments unchanged.

| Flag in the training split | Lift | Stack |
|---|---:|---:|
| Retained episodes | 31 | 40 |
| Earlier grasp followed by a sustained gap | 10 | 10 |
| Close and reopen near jaw contact | 12 | 19 |
| Either of those first two flags | 14 | 21 |
| Successful grasp delayed by at least 30 commands | 12 | 13 |
| Supported off-center by more than 5 mm, including while held | — | 19 |
| Supported release over 5 mm off center | — | 10 |
| Detected active realignment after a supported miss | — | 18 |
| Lost grasp followed by a regrasp during transport | — | 9 |
| No flags under the combined rule | **15** | **11** |

Counts overlap. These are command-level proxies for attempts and recovery. Brief jaw contact, deliberate repositioning and noisy contact readings can disagree with the operator's intent. The 15 clean Lift episodes include nine replayed holds and six height-only prefixes. The 11 clean Stack episodes include six simulator-assisted continuations. “Clean” describes what happened in the replay. It does not certify the motion as entirely human or optimal.

The [release builder](https://github.com/pakhomovee/embodied-ai-vlm/blob/261f079cd97b2f52aa2fa00a0891c66fa5911448/scripts/build_bc_release.py) marks the first detected grasp command and the preceding 15 commands as closure. Once the first grasp fires, a second closure can be labeled lift. For example, `lift-33-kd28dgin` grasped at frames 107 and 197 and lost the cube both times. The grasp at 261 led to the height crossing at 288. The first and successful closures were 5.13 seconds apart. In `stack-43-at7igy8u` the first grasp briefly raised the cube about 34 mm. A later grasp at frame 220 yielded stable pickup at 241.

### Stack placement corrections

The original D-series detector at `e510874` looked for a sustained release outside the centering tolerance. The operator also reported sliding or lifting red again while still touching it. The revised detector counts sustained off-center support regardless of release. This finds nine additional training episodes. Seven already had other retry flags. The two newly excluded from the clean subset are `stack-14-4akwu2ed` and `stack-18-5ykvyjjo`, reducing that subset from 13 to 11. All 40 remain available in D0–D2. In validation, 5 of 10 have off-center support and 2 of 10 have an off-center release. All ten stay in validation.

| Training example | What the replay shows | What the labels preserve |
|---|---|---|
| `stack-14-4akwu2ed` | Red touches down off-center at frame 215. The operator keeps holding it, lifts slightly and recenters it. | Extra credit for commands 265–272, before the final release at 282. |
| `stack-7-9cyj67jz` | Two off-center releases. The second lasts 137 commands, about 4.57 seconds. | Keep the nudges at 189–193 and 331–334. Downweight the intervening wait at 194–330. |

Across the 40 training episodes the rule marks 344 commands as part of a realignment window. Of these, 98 occur while red is still supported outside tolerance. The earlier D2 rule gave 49 of the 344 the failure weight. These retrospective labels measure geometric progress, not the operator's intent. Slow adjustments, corrections made by moving green alone and contacts invisible at the 30 Hz sample boundary may be missed.

### What the current sampler emphasizes

For an episode with N commands and P phases, a start in a phase of length L receives weight 0.5 + 0.5 × N/(P × L). These weights sum to N. The original [video batch sampler](../src/so101/data/demonstrations.py) draws with replacement in groups of up to four episodes. To measure supervision on a target command, distribute each start's weight equally over its valid actions up to the 30-command horizon and sum the overlaps.

| Expected exposure under D0 | Lift | Stack |
|---|---:|---:|
| Closure start weight whose chunk ends before the successful grasp, as a share of all closure weight | 40.1% | 41.0% |
| Same start weight as a share of all training starts | 7.0% | 5.2% |
| First vs successful 16-command window, start weights on delayed episodes | 3.47× | 2.99× |
| First vs successful window, target loss weights including overlapping chunks on delayed episodes | 1.53× | 1.65× |

The first two rows use all training episodes. The ratios use sums over episodes delayed by at least one second. This measures expected exposure, not the gradient magnitude or the fraction of all commands that were mistakes.

### Held-out evidence

We evaluated the saved epoch-20 A0 actors on CPU using every unaugmented validation start. We averaged normalized, masked chunk L1 across the 16 starts ending at the successful grasp in each demonstration and then averaged episodes within each group.

| Task | Under one second of delay | At least one second of delay |
|---|---:|---:|
| Lift | 0.0785 (7 episodes) | 0.0983 (2 episodes) |
| Stack | 0.1054 (6 episodes) | 0.1125 (4 episodes) |

These are small, observational groups. Difficult resets could cause both more retries and larger errors. The December 14 12:50 Shanghai time M0 Lift snapshot reached epoch 14 of 20. At its latest rollout checkpoint, epoch 10, there were 19 contacts, five grasps, two timely pickups and zero 5 cm crossings in 20 selection episodes. Its export contained no actor weights. The A0 probe and the M0 rollouts are separate evidence. Neither establishes that demonstration quality causes the shortfall.

## Reproducing the audit

From the repository root with the training environment and the frozen simulation collection installed, run the following. The optional second command requires the original `{lift,stack}-chunk-bc-v1-s42/best.pt` and `best.json` under `runs/`.

```bash
PYTHONPATH=src .venv/bin/python -m scripts.audit_bc_attempts --output runs/grasp-attempts.csv
PYTHONPATH=src .venv/bin/python -m scripts.audit_bc_attempts --baseline-root runs --output runs/grasp-attempts-a0.csv
```

The [committed CSV](records/grasp-attempts.csv) comes from the first command. All indices are zero-based. Spans include the first frame and exclude the end. `event_frame` is the action containing Lift's first 5 cm crossing or Stack's first physics-confirmed pickup. The second command adds validation-only A0 closure errors and checks full validation L1 against each saved run.

## D0–D4 design

Both tasks use simulation alone to isolate demonstration quality. All variants use the M0 absolute chunk architecture, previous-command conditioning off for Lift and full for Stack, 30 predictions, five executed commands, pretrained ResNet-18, seed 42, batch size 32 and 20 epochs. The release builder and deployment actor are unchanged. Only the sampler and supervised loss use the retrospective labels.

| Variant | Training data | Start sampling and target supervision |
|---|---|---|
| D0 | Entire training split | Original phase labels and masked L1. This is the matched control. |
| D1 | Entire split | Move closure and final placement to the events that succeeded. Sample realignment windows together with release. Retain ordinary masked L1. |
| D2 | Entire split | Multiply D1 start weights by the role weights below. Apply the same relative weights to each valid target inside the chunk. |
| D3 | Clean episodes only | Resample D1 starts with replacement to match D0's full update budget. |
| D4 | Clean episodes, then successful corrections | Match D3 for epochs 1–10. In epochs 11–20 replace 25% of starts with successful recovery segments. Use the same model and optimizer throughout. |

### How phases and attempts are defined

Each observation and previous command precedes action t. The logged diagnostic at t measures the outcome of that action. We use future events exclusively to classify training targets and offline diagnostic groups. No future state, phase, contact or object pose enters the policy.

- **Successful acquisition.** Find the first frame of the final uninterrupted run of sampled grasp states leading to the verified milestone. Closure spans that frame and the previous 15. Earlier motion is grouped as approach. Subsequent motion is lift until the milestone. Only verified Lift holds have a hold phase. The human Lift recordings ended at height and the replay builder supplied hold extensions.
- **Acquisition retry.** Flag any previous grasp lasting at least three observations followed by at least ten consecutive observations without grasp before reacquisition. Also flag a local minimum in the gripper target with a drop and reopening of at least 15 percentage points within 30 frames on either side, near jaw contact within ten frames, before the successful grasp. The third flag catches a delay of at least 30 frames from the original closure end, including brief physics-tick grasps missed at control boundaries.
- **Stack placement.** Starting one command after verified pickup, require red supported on green, green supported by the table and horizontal center separation strictly above 5 mm for at least three consecutive frames. This is a placement retry even if the jaws never open. Record the subset with three consecutive released frames separately. A gap of at least ten ungrasped frames followed by a regrasp of at least three frames before final placement also counts as a retry. The release phase begins up to 15 commands before the final continuous centered, supported and released interval, clipped to start after the last retry. Other post-pickup frames default to carry.
- **Active realignment.** After the first supported miss, consider runs with red jaw contact at the current or previous sample and a pre-action offset above tolerance. Within each run, compare the state before each command to the result of up to five commands, stopping at the run boundary or final placement. Require at least 1 mm improvement in horizontal separation, both with the measured green center and with green fixed at its initial position for that window. From the window end through final placement the offset must stay below its starting value. Keep the union of qualifying windows, excluding the first frame of each sustained miss and sustained off-center releases. This can capture a slide, a nudge or a lift and reposition. Share the release sampling budget to avoid giving a very short nudge an entire phase's probability.
- **Clean.** No acquisition or placement retry flags. Timing, criterion and assisted provenance remain recorded separately. Clean selection never changes the validation set or the seed exclusions.

### D2 and D4 boundaries

For D2, failed intervals include 15 preceding commands and the unsuccessful grasp, near-contact trough, off-center touchdown, sustained off-center release or carry loss itself. In a flagged acquisition, use all earlier sampled grasp intervals and qualifying troughs. Limit placement failure windows to frames after pickup. Intervening motion before the successful closure or placement is corrective. Detected realignment takes priority over overlapping lead-in penalties and gaps in grasp. A one-jaw nudge can improve placement.

| Action role | D2 weight |
|---|---:|
| Ordinary approach, lift, carry and hold | 1.0 |
| Failed motion | 0.2 |
| Corrective repositioning | 0.5 |
| Successful closure | 1.5 |
| Active realignment | 1.5 |
| Final placement and release | 1.5 |

For each start, take the mean absolute error over the six joints at each offset. Sum these errors times their target weights and divide by the sum of valid target weights. Average the resulting losses over starts. Padding has zero weight. A chunk entirely in one role still has unit total loss weight, so start sampling controls how frequently such chunks train the model. `train_objective` records this weighted loss. `train_l1` remains the unweighted metric on valid targets in the sampled batches.

For D4, retain the segment after the final failed acquisition through the milestone and, for failed placements, the segment after the last retry through the end. Also retain active realignment windows, even before the last retry ends. Exclude all failed targets. At a gap, truncate the chunk even when another recovery begins within 30 steps. Preserve the true past observations and previous issued command at each recovery start. Training sequences are never spliced. The 25% quota rounds down over the full epoch. These settings are experimental choices.

### Reading the results

The [launcher](../scripts/run_mixed_bc.py) runs Lift then Stack for each variant. It selects on the same 20 resets at epochs 1, 5, 10, 15 and 20. Lift ranks height by 300, then timely pickup and hold. Stack ranks task success, timely pickup and supported release. Lower held-out issued-command error breaks ties. Each `best.pt` receives 100 autonomous development trials from seed 610000. Compare paired outcomes against D0 separately per task. Keep confirmation and test seeds reserved.

Check D1 against D0 for the effect of relabeling, D2 against D1 for weighting and D4 against D3 for adding recoveries. D3 reduces scene diversity and changes sampling frequency. Compare pickup, height and complete success alongside grasp and release. A lower training objective alone cannot promote a model. The same full unaugmented split is used for offline diagnostics across variants, including D3 and D4. Group names in `offline.csv` include `attempt/clean`, `attempt/retry`, `attempt/successful_closure`, `attempt/failed` and `attempt/recovery` when present. Original phase groups remain available for comparison.

For Stack, inspect `attempt/realignment` in `offline.csv` for the diagnostic starts that fall in those windows. The dashboard and summary export report trials with off-center support, the subset released off-center and full completions among the former. `success_given_off_center` is undefined when there are no such trials. Check the denominator alongside unconditional completion and pickup. A policy can avoid misses by never reaching the placement stage. The [rollout detector](../src/so101/evaluation/placement.py) uses the same three-frame rule. The original physics scorer, 5 mm centering threshold, 0.5 s dwell and checkpoint selection are unchanged.

## Local verification and GPU status

**The ten full D-series GPU runs are pending.** Local CPU checks used two batches per epoch over two reduced epochs for all ten combinations, including D4 resume and an exported dashboard archive. The one-demo preflight loss fell from 0.4961 to 0.0377 on Lift and from 0.5661 to 0.0389 on Stack. These check learning and data flow only.

After updating the placement detector we repeated the five reduced Stack runs, checked the 90-episode audit and ran all 104 tests locally, including the physical Stack reference and headless browser checks. The `--demo-study` launcher now uses `runs/bc-demos-v2/` to keep any v1 results separate.

We also generated all 20 sampler epochs from the frozen release for every variant. All batch sizes and update counts matched D0. D4 matched D3's sampled indices through epoch 10. The counts below are sampling budgets, not completed GPU training results.

| Scheduled quantity | Lift | Stack |
|---|---:|---:|
| Starts per epoch | 9,367 | 11,507 |
| Distinct clean starts available | 4,002 | 2,572 |
| Distinct successful recovery starts available | 1,254 | 2,451 |
| D4 recovery draws per epoch after warmup | 2,341 | 2,876 |
| Optimizer steps per 20-epoch run | 5,927 | 7,291 |
