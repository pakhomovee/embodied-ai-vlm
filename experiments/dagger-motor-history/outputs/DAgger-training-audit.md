# DAgger training audit

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

29 December 2026 · `SO101-single82-capped-expert-r9` · [Training specification](../spec.md) · [Previous evaluation results](DAgger-capped-expert.md)

**Keep the current checkpoint and replay.** The two issues worth addressing first are the evaluation interface and the effect of stress jitter on Lift sampling. The audit kept the live trainer, replay and standard evaluation unchanged.

## Same checkpoint, different evaluation interface

The [standard evaluator](../archive/uncapped/scripts/validate_physical.py#L106) uses the older MT-06 wrapper. Its fallback B offsets change the angles seen by the model, including both parts of motor history. The wrapper removes these offsets from outgoing arm targets. The right elbow offset is −10.91° and the left elbow offset is −5.56°. Training uses [follower readings with randomized calibration](../trainer/src/so101/data/expert_bc.py#L94). Its [simulator driver](../trainer/src/so101/actuator/joints.py) handles the fitted geometry internally.

The MT-06 gripper opens to 46 follower points and usually closes by 3 per tick before switching to a feedback hold. The [training gripper](../trainer/src/so101/actuator/gripper.py#L55) opens to 48% and closes to 10% of mechanical travel, moving by 10 percentage points per tick. On the latest right jaw these correspond to approximately 50.64 and 24.64 follower points.

The [paired tests](../audit/diagnostics/compare.py) held the actor, image pipeline, starts, limits and physical servo simulator at `256cc90` fixed within each round. The angle test set only the wrapper offsets to zero. The jaw test used the training rule with the latest simulator's jaw limits. All physical calibration remained active. A control rerun of round 10 Lift 0 reproduced the standard command, feedback, distance and final-state arrays bit for bit.

| Actor | Interface | Lift | Stack | Sort | Total |
|---|---|---:|---:|---:|---:|
| 9 | Standard | 5/5 | 1/3 | 0/3 | 6/11 |
| 9 | Follower angles and training jaw | 5/5 | 3/3 | 0/3 | 8/11 |
| 10 | Standard | 4/5 | 1/3 | 0/3 | 5/11 |
| 10 | Follower angles only | 5/5 | 2/3 | — | 7/8 |
| 10 | Training jaw only | 5/5 | 0/3 | — | 5/8 |
| 10 | Follower angles and training jaw | 5/5 | 3/3 | 0/3 | 8/11 |

The [paired scores](../audit/diagnostics/paired-scores.csv) show a larger effect from the interface than from one round of training on these starts. The standard score went from 6/11 to 5/11. With both training conventions it stayed at 8/11. Keep the standard series for continuity and track the second series separately. Eleven fixed starts cannot establish a general regression or hardware transfer.

For round 10, Lift 35 recovered with either change. Stack 22 required both. The training jaw alone lost Stack 75. Both checkpoints placed red but never grasped green on all three Sort starts under either complete interface. The left jaw was open at its closest approach to green. These cases warrant a separate check of left-arm approach, wrist images and closing time.

## Replay and supervision

The [buffer scan](../audit/diagnostics/scan-10.csv) covered all 120,000 decisions from 6,073 episodes in rounds 1–10 and all 81,024 actual round 10 draws. All 12,000 relabeled decisions appeared in training. Replay supplied 57,024 draws from rounds 1–9. The accepted exception concerns which states were retained in round 10. The original shortlist is still documented in the [restart notes](../spec.md#round-10-restart).

The [checks](../audit/diagnostics/scan.py) verified checkpoint ancestry, recorded commands, the 16 causal command and feedback pairs, queued targets, both expert rate bounds, valid masks and absolute limits. An independent calculation of the optimal bias-compensated, delay-aligned actions gave a maximum normalized error of 5.02 × 10⁻⁸ in the production loss. In 31 round 10 windows the episode ended before a new arm command could arrive. They correctly supplied zero arm loss and retained immediate jaw supervision.

Among 79,805 valid first-arrival joint targets, the old student rate limit would have made [10,727 unreachable](../audit/diagnostics/arm-commands-0010.json). With only absolute limits, 1,679 remain unreachable, or 2.1%. The loss projects those targets to feasible commands. Students actually exceeded the old rate bound 9,153 times on first commands. No round 10 expert-derived first target required a change over 90°.

I [replayed](../audit/diagnostics/handoff.py) all 12,000 round 10 expert branches from their recorded student trajectories. Every valid arm target, close bit, phase and validity mask matched the saved labels exactly. Every teacher jaw command agreed with the training decoder within 0.001 follower points.

On the [same 590 Lift starts](../audit/lift-followup.csv) with the former wrist jump, restoring the expert limit reduced falls from **208 to zero**. In the [full 4,000-window Lift set](../audit/diagnostics/handoff-10.csv), six other branches from four episodes ended in a fall. Three began without a grasp. Of 2,678 windows starting with a grasp, 2,668 still had it on the last tick. Each branch lasts at most 30 ticks, and some overlap. These counts cannot be interpreted as independent episode success rates.

All [12,000 new round 11 decisions](../audit/diagnostics/arm-commands-0011.json) from 615 episodes passed the [lineage, teacher, command history and jaw checks](../audit/diagnostics/fresh.py). The largest change from the previous command to the first feasible bias-compensated target was 19.59°. Absolute limits still constrain 1,355 of 79,760 first-arrival joint targets (1.7%). The old rate limit would have constrained 10,571.

## Why stress Lift keeps timing out

These are [round 11 collection outcomes](../audit/diagnostics/collection.csv) for the frozen round 10 policy in the original simulator, counting only base starts. All three groups retain the simulator's own moderate variation.

| Task | No extra motor error | Moderate | Stress |
|---|---:|---:|---:|
| Lift | 59/60 | 95/100 | 0/40 |
| Stack | 53/60 | 69/100 | 11/40 |
| Sort | 45/60 | 60/100 | 15/40 |

Collection allows 45 seconds and requires keeping the raised cube steady for three seconds within 3 mm and 3°. The short evaluation counts a grasped lift to 5 cm within ten seconds. In the [40 stress Lift traces](../audit/diagnostics/stress-hold.csv), 39 grasped the cube, 38 reached the required height and 34 did so within ten seconds. Of the 38, 26 kept the cube grasped and raised from then on. Motion reset the stability timer in all 38. The longest stable interval across the group was 0.63 seconds. Every episode timed out.

**Changing just the subsequent jitter changed the fixed-hold result from 0/38 to 38/38.** The [paired experiment](../audit/diagnostics/hold_pair.py) forked each lifted state at 6.5 cm or higher. Both branches closed the jaw, preserved pending commands, then issued the same fixed, bias-compensated hold for up to four seconds. Both kept the sampled bias, delay and contact physics. Only one branch kept adding stress jitter. These [results](../audit/diagnostics/stress-pair.csv) isolate a failure of the hold criterion under sustained disturbances. They measure a fixed hold after the policy has lifted the cube.

The stress model applies correlated noise every tick, even at rest, with stationary standard deviations of 1.5°, 5°, 5°, 3° and 5° across the joints. The [sampler](../trainer/scripts/learner.py#L67) favors failures, recovery tags and high losses. In round 10, stress contributed 800/4,000 distinct Lift decisions (20%) and 1,313/4,000 priority draws (32.8%), or 2,113/8,000 fresh Lift draws overall (26.4%). This spends extra training on some timeouts driven by jitter. The audit does not establish how much this affects the learned policy.

For the next controlled comparison, keep the stress cases and record lift and stable hold separately. Remove the failure boost for episodes that kept a grasp and height but lost the stability timer to motion. Measure tracking variation at rest separately from motion before changing the jitter distribution.

## What the motor history learns

The [round 10 auxiliary predictions](../audit/diagnostics/fresh-aux-5.csv) use all round 11 decisions with at least five valid command and feedback pairs. Bias errors are mean absolute errors per joint. The delay baseline always predicts zero ticks.

| Extra motor error | Decisions | Bias error | Zero-bias baseline | Exact delay | Zero-delay baseline | Within one tick |
|---|---:|---:|---:|---:|---:|---:|
| None | 3,520 | 0.48° | 0° | 99.6% | 100% | 99.97% |
| Moderate | 5,893 | 0.92° | 2.54° | 41.6% | 22.0% | 70.3% |
| Stress | 2,385 | 1.89° | 3.00° | 40.9% | 24.2% | 70.3% |

The encoder estimates part of the systematic bias. Exact delay is still difficult under perturbations. The actor uses the encoder's continuous representation directly, so a wrong delay class need not cause a wrong action.

I compared [600 decisions](../audit/diagnostics/fresh-predictions-5.csv), one randomly sampled eligible decision from each base episode, 200 per task. Each has at least five valid pairs and one valid arrival. Arm error averages absolute differences between the commands the student would send and the feasible delay-aligned expert targets after bias compensation, over up to five valid ticks. Jaw disagreement compares the immediate close bits. The last column counts first-five arm outputs clipped by absolute bounds.

| Checkpoint | Arm error | Jaw disagreement | Clipped joint outputs |
|---|---:|---:|---:|
| 9 | 3.21° | 6.23% | 6.88% |
| 10 | 3.13° | 6.20% | 4.06% |
| 10 with motor history masked | 3.73° | 5.72% | 4.22% |

Motor history reduced mean arm error by 16% against the masked version on these inputs. The jaw result moved slightly the other way. Round 10 improved over round 9 on Stack and Sort while Lift error rose from 3.57° to 3.65°. These states came from the round 10 actor. This is a same-input check of predictions, and it cannot establish a change in closed-loop success.

## Motor coverage

Round 10 generated the round 11 training data and both evaluation sets. The [coverage check](../audit/diagnostics/results.py) compares 95th percentiles of absolute values for three tasks, five joints and three metrics. Tracking error pairs the measured angle with the command four ticks earlier. Bias is the median error per episode and arm. Change is the difference between consecutive tracking errors.

| Latest simulator reference | Stress ≥1× | Stress ≥2× | All conditions pooled ≥1× | Smallest stress margin |
|---|---:|---:|---:|---:|
| [Standard](../audit/diagnostics/coverage-11-standard.csv) | 45/45 | 35/45 | 42/45 | 1.12× |
| [Training conventions](../audit/diagnostics/coverage-11-both.csv) | 45/45 | 41/45 | 43/45 | 1.12× |

The narrowest stress margin was shoulder-lift tracking error during Lift in both comparisons. One of five standard Lift shoulder-lift bias values lay 0.025° outside the entire observed training range. The 2× target remains incomplete. Increasing jitter across the board could aggravate the hold problem. These measurements compare error magnitude on different trajectories and cannot establish matching dynamics.
