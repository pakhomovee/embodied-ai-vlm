# DAgger run 1 — motor adaptation from command history

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

**Four-hour run on the RTX 4090 Laptop GPU**, 29 December 2026, 12:18:49–16:18:49 Hong Kong time. The budget includes collection, optimizer updates and the fixed evaluations. [Canonical results](DAgger-canonical.md) · [Run files on the secondary drive](../provenance/parent.json)

## Initialization

Use **actor 0 only** from the [round-82 checkpoint](https://huggingface.co/StanleyYang/so101-multitask-22854fb2/tree/ec79519d2e0f2fbb069cac5006db32e6d2bf976c/runs/22854fb2efef489d8891df28c087a6ab/round-000082). Its source SHA-256 is `5b5f2977cbd7b2feb2c7709456a8e95cd2d29b03a95b25bb25786643b27b8ae0`. Start with empty replay and optimizer state. No previous-run examples, TA demonstrations or external corrections enter training.

- Retain all 196 state tensors, ResNet-18, the width-192 Transformer, frames at ticks −15, −10, −5 and 0, and the 30-step relative action head. Execute five commands per plan.
- Add a shared width-64 GRU for each arm’s previous 16 pairs of issued commands and next measured positions at 30 Hz. Input features cover five joints, their tracking errors and first differences. Mask reset padding.
- Project the GRU output to 192 dimensions and add it to the latest joint token through a trainable gate initialized to zero. This preserves actor 0 exactly at initialization. The new branch adds 29,771 parameters. Bias and delay heads provide auxiliary supervision only.

## Per round

Freeze the preceding checkpoint for collection. Use the original round-82 `ta_console` simulator and recovery expert. Draw every episode from the original moderate `sim2real` tier, preserving its nominal subsets for appearance, physics and calibration. Apply the additional motor conditions independently. Keep five blocks of 40 base episodes per task, **600 base episodes per round**. Reserve 20 distinct decisions per base episode, topping up short episodes on new seeds in the same motor condition and domain tier. Each block contributes 800 windows per task. This fixed quota preserves the motor split even when easy episodes finish quickly.

Select from up to 48 decisions per episode with quarter coverage, phase changes, disagreement, recovery and stalls. Use **12,000 distinct fresh windows** each round, 4,000 per task. Make one guaranteed pass and 12,000 prioritized draws. Add replay only from earlier rounds of this run, following the original age bands and rounding to batches of 64.

| Round | Current draws | Replay draws | Total draws | Updates |
|---|---:|---:|---:|---:|
| 1 | 24,000 | 0 | 24,000 | 375 |
| 2 | 24,000 | 11,968 | 35,968 | 562 |
| 3 | 24,000 | 24,000 | 48,000 | 750 |
| 4 | 24,000 | 30,016 | 54,016 | 844 |
| 5 | 24,000 | 36,032 | 60,032 | 938 |
| 7 | 24,000 | 48,000 | 72,000 | 1,125 |
| 15 | 24,000 | 72,000 | 96,000 | 1,500 |

Seed 42, BF16, AdamW, weight decay 0.0001, gradient norm cap 1. Learning rates are 1e−6 for the backbone, 1e−5 for other inherited weights and 1e−4 for new weights. Carry optimizer and RNG state forward. Save after each training block and verify each round checkpoint.

## Motor perturbations and labels

Each task block uses 12 clean, 20 moderate and 8 stress base episodes. Replace the built-in delay with a single arm queue. After calibration and command limiting, drive stock physics with `clip(u[t−d] + b + ε[t])`. Initialize the queue with measured reset positions. Preserve the immediate gripper logic. Keep all sampled settings hidden from the policy.

| Condition | Extra delay | Constant bias per arm joint | Disturbance at 30 Hz |
|---|---|---|---|
| Clean | 0 | 0 | None |
| Moderate | Uniform 0–4 ticks | Uniform ±5° | Independent Gaussian, SD 0.1° |
| Stress | Uniform 0–4 ticks | Uniform within ±[3, 10, 8, 3, 6]° from round 2 | Correlated Gaussian, SD [1.5, 5, 5, 3, 5]° |

Joint order is shoulder pan, shoulder lift, elbow, wrist flex and wrist roll. Round 1 used ±5° on shoulder lift. Replaying identical student commands showed little headroom for sustained shoulder error, so the stress range doubled on this joint only. The stress share remains 20%. Delay is fixed per episode. Stress follows `ε[t] = 0.8 ε[t−1] + 0.6 σ z[t]` from a stationary Gaussian initial draw. The [initial calculations](DAgger-coverage.md) used an earlier learned motor model before clipping and physics. The [current coverage audit](DAgger-physical-coverage.md) compares realized tracking, bias and per-tick changes after physics to the latest servos. Report 1× and 2× coverage separately.

Replay the exact student prefix and queued targets. The expert takes the gripper immediately and the arm after the pending queue drains. Compare predicted, limited physical targets plus bias at tick k against expert targets at k+d. Mask missing labels and renormalize. Keep noise in rollout, gripper labels at k, and the original localization and grasp losses. Add 0.05 times normalized bias MAE and 0.05 times delay cross-entropy after five observed pairs.

From round 3, add independent placement variation to one third of eligible non-nominal physics and camera draws. The arm mount gets up to ±7 mm in X and Y and ±5.5 mm in Z. Wrist camera translation gets up to ±2.5 mm per axis. Together with the native ranges this allows ±12 mm in X and Y, ±5.5 mm in Z and ±7.5 mm at the wrist. The [station comparison](DAgger-station.csv) gives the measured offsets in the same coordinates. Keep the original nominal draws and simulator physics.

From round 4, vary the folded reset on a subset of non-nominal calibration draws. The original rule sets the starting angle to `a × home + b` and the encoder then reports `(q − b) / a`. This can leave the policy seeing almost the same starting angle even when the physical pose changes. Propose a separate offset one third of the time on eligible draws. Sample pan ±16°, shoulder lift −12° to +26°, elbow ±7° minus a quarter of the shoulder change, wrist flex ±8° minus 30% of that change, wrist roll ±18° and opening −2 to +9 percentage points. In one eighth of dual-arm proposals, start the arms turned apart by 25° to 85° and use shoulder lift 0° to 30°. Clip to conservative joint bounds.

Test up to three candidates in original simulator physics. Check for unexpected contacts, more than 3° of settling or a gripper frame below 25 mm. Fall back to the unchanged reset if all fail. In round 4, 153 of 600 base episodes proposed a change and 123 passed this check across the three tasks. This was a range adjustment after checking the test domain. No recorded starting pose, command or TA frame is copied into training. [Check reset coverage](DAgger-reset-coverage.csv).

## Same test every round

Evaluate the initialized actor and every trained checkpoint with the latest available simulator, [commit `256cc90`](https://github.com/pakhomovee/embodied-ai-vlm/commit/256cc90f64cde6bc86ef34b2b0f1ac2162949dc4), station 8490, physical servos, wrist fit, `ta-rgb-v1` cameras, five-command replanning and no external correction. Each evaluation can run alongside collection by the same frozen checkpoint. A new optimizer round waits for both to finish. TA initial states and object poses are used only for evaluation.

| Task | Starts | Limit | Initialized actor |
|---|---|---:|---:|
| Lift | 0, 13, 16, 28, 35 | 10 s | 0/5 |
| Stack | 22, 37, 75 | 13 s | 0/3 |
| Sort | 4, 36, 93 | 45 s | 0/3 |

Round 0 matched the unmodified actor exactly on 12,600 action values from these starts and 5,760 synthetic GPU values across FP32 and BF16. These repeated starts track progress. Hardware transfer needs separate evidence.

## Execution

The [training folder](../provenance/parent.json) contains a foreground runner, `./run.sh`. The secondary drive’s `STOP` file blocks the runner and evaluations. The runner enforces the end time, resumes from completed blocks, and stores checkpoints, traces, code snapshots and logs on that drive. The experiments in `correction/` stay separate from DAgger.

At every fifth replan, an extra diagnostic masks the command history on the same observation and records how much the predicted joint commands and gripper decisions change. Only the normal policy output drives the simulator.
