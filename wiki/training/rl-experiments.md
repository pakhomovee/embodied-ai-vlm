# Lift reinforcement learning experiments

14 December 2026 · RTX 4090 Laptop GPU · simulation only

**Keep the frozen action-chunk BC checkpoint.** It completed 56 of 2,048 held-out lifts. The three selected GRPO policies completed 54, 50 and 50. The larger batch and broader curriculum supplied more informative groups. Standardizing the inputs made the correction depend on the observation. Increasing the learning rate moved the policy further. None of these experiments demonstrated an improvement in the required three-second hold.

For the next experiment I would test stability after pickup before spending more compute on this objective. Start with a paired development-only ablation of command smoothing near a stationary grasp. Gate it using only deployable joint history and predicted commands. Check for both missed pickups and interrupted holds. Keep the simulator, three-second criterion and binary reward fixed. Repeat a promising result across independent training seeds and verify on fresh resets.

## Paired test

We fixed the primary candidate from development results before testing. It was GRPO 3, update 30. Each policy saw the same 2,048 reset IDs from 700000 through 702047, disjoint from demonstrations and all five residual training logs. We used deterministic actions, batch size 16 and the same laptop, simulator and task settings throughout.

| Policy | Grasps | Pickups | 5 cm by step 300 | Hold ≥1 s | Full successes | Rate (Wilson 95% CI) | Gained / lost vs BC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen BC | 677 | 340 | 208 | 99 | **56** | **2.73%** (2.11–3.53) | — |
| GRPO 2 · update 5 | 673 | 349 | 205 | 116 | 54 | 2.64% (2.03–3.42) | 45 / 47 |
| GRPO 3 · update 30 | 664 | 351 | 220 | 116 | 50 | 2.44% (1.86–3.20) | 42 / 48 |
| GRPO 4 · update 20 | 657 | 343 | 216 | 111 | 50 | 2.44% (1.86–3.20) | 41 / 47 |

The primary candidate shared only 8 successes with BC. It won on 42 additional seeds and lost 48. Both failed on the other 1,950 seeds. The difference was **−0.29 percentage points** with an approximate paired 95% interval of **−1.20 to +0.62 points** and an exact two-sided McNemar p-value of 0.598. The interval uses the sample standard error of the per-seed difference in binary outcomes. The result is compatible with modest gains or losses. The interval measures variation across resets. All runs used training seed 42.

**The last two seconds are a useful place to look.** BC completed 56/99 episodes that reached one second of hold, compared with 50/116 for GRPO 3. Of the latter's 66 one-second holds that fell short, 19 reached at least 2.5 seconds and 49 had a speed interruption somewhere in the episode. These groups can overlap. The resets that reach each milestone differ by policy, and the interruption log alone cannot identify the cause of the last failed hold.

For context, we also evaluated two earlier policies on the first 640 test seeds. Frozen BC and final residual PPO each completed 13/640. GRPO 1 at update 5 completed 17/640, gaining 13 and losing 9 against BC (paired p = 0.523). This smaller comparison was exploratory. Its seeds are a subset of the test above.

## What led to these experiments

The original paired comparison used the same 100 Lift resets. Single-command behavior cloning (BC) on the laptop achieved 6 grasps, 3 pickups and no full successes. The epoch-20 action-chunk policy on a cloud RTX 3080 Ti achieved 39 grasps, 22 pickups and 3 successes. That made the chunk checkpoint a plausible starting point. The hardware differed, and the counts are small.

We kept [Lift](../../configs/lift_hold_env.yaml) at 390 controls, 30 Hz control and 240 Hz physics. An opposing-jaw grasp must hold the cube bottom at least 5 cm above the table for 3 uninterrupted seconds. Drift must stay within 1 cm and filtered linear and angular speed within 0.02 m/s and 0.25 rad/s. A pickup is a separate half-second grasp with 2 cm clearance. A fast height crossing can precede a qualifying pickup.

### PPO and the exploration noise probe

- The earlier single-command PPO run reached update 500. All five 12-seed validations had zero successes. The median rollout rate was 249 controls/s. The legacy log is missing the update-100 metrics row.
- [Residual PPO](../../configs/chunk_ppo.yaml) froze the chunk decoder and trained a small head plus a privileged critic with shaped rewards. It replanned every five controls and cached decoder features for learning. Median throughput was 1,186 controls/s. The two runs differed in workload and validation seeds. During overnight GRPO, observed GPU power also fell from about 80 W to 36 W, with rollout throughput settling near 700 controls/s.
- Across 1,600 residual PPO training episodes the longest continuous hold was 2.296 s. Speed appeared in 1,014 of 1,040 hold-interruption flags. Validation went from 2/64 to 0/64. On 192 additional matched random seeds BC won 5, PPO won 4, and both failed 183. No success was shared.
- On the 16 training resets with the longest PPO holds, deterministic BC won 3/16. With four independent noisy rollouts per reset, a noise standard deviation of 0.10 times joint slew gave 0/64 successes, 0.03 gave 9/64 and 0.01 gave 8/64. The probe used deliberately easy seeds. It motivated smaller exploration noise, without estimating generalization.

### Success-only GRPO

Each group has four episodes starting from one reset. Each decision samples a six-axis Gaussian offset shared by five absolute command proposals. We use a fixed standard deviation of 0.03 in units of each axis's per-control slew limit. Only a full success earns 1. Every failure earns 0. No critic, intermediate reward or discount enters the update.

The [learner](../../src/so101/trainer/grpo.py) standardizes returns within a group, averages the clipped objective over each episode's decisions, and trains on mixed groups. All-tie batches skip the optimizer. There are two full-batch Adam epochs, a 0.1 clip and a 0.01 per-decision KL stop. The reward is the same for curriculum and random resets. The curriculum reuses training reset IDs only. Each action is sampled afresh.

| Run | Updates | Groups per update | Curriculum groups | Eligible training resets | Input standardization | Learning rate |
|---|---:|---:|---:|---|---|---:|
| GRPO 1 | 25 | 16 | 4 | 21 with ≥1 s hold | Off | 3e-6 |
| GRPO 2 | 50 | 64 | 32 | 211 with 5 cm crossing | Off | 3e-6 |
| GRPO 3 | 50 | 64 | 32 | Same 211 | On | 3e-6 |
| GRPO 4 | 30 | 64 | 32 | Same 211 | On | 3e-5 |

The first scale-up changed the batch, training duration and reset distribution together. Runs 2 and 3 used identical training settings except feature standardization. All 256 episode records from the first update matched exactly before optimization. Run 4 tests a tenfold learning-rate increase against the first 30 updates of run 3.

## What was learned during rollouts

| Run | Full successes / episodes | Curriculum | Random | Mixed groups | Unique mixed seeds | Median step KL |
|---|---:|---:|---:|---:|---:|---:|
| GRPO 1 | 70 / 1,600 | 53 / 400 | 17 / 1,200 | 45 / 400 | 23 | 3.34e-5 |
| GRPO 2 | 774 / 12,800 | 637 / 6,400 | 137 / 6,400 | 550 / 3,200 | 227 | 1.76e-5 |
| GRPO 3 | 766 / 12,800 | 631 / 6,400 | 135 / 6,400 | 554 / 3,200 | 226 | 6.23e-6 |
| GRPO 4 | 460 / 7,680 | 379 / 3,840 | 81 / 3,840 | 322 / 1,920 | 172 | 7.14e-4 |

The larger batches raised the average number of mixed groups per update from 1.8 to 11.0. About four fifths of run 2's mixed groups came from the curriculum. Its 6.05% overall training success rate includes a 9.95% curriculum rate and a 2.14% random rate. Random draws may revisit prior training seeds. Neither split measures held-out performance.

KL measures the shift from the preceding policy on the full rollout after each active update. Runs 1–3 had zero clipped ratios at the end of updates. Run 4 averaged 4.32% outside the clip range. For the same first 30 updates, runs 3 and 4 each had 460 training successes, including 83 and 81 on random draws respectively. The higher learning rate moved the policy appreciably further without increasing that count.

The episode files retain independent milestone flags, first-event times, longest hold, interruption reasons, reset and group IDs, plus one furthest-stage label. The columns below count any occurrence before episode end.

| Training run | Contact | Grasp | Pickup | 5 cm | Hold ≥1 s | Success |
|---|---:|---:|---:|---:|---:|---:|
| Residual PPO | 937 | 549 | 265 | 211 | 21 | 0 |
| GRPO 1 | 1,047 | 679 | 396 | 303 | 132 | 70 |
| GRPO 2 | 9,958 | 7,447 | 4,785 | 3,883 | 1,700 | 774 |
| GRPO 3 | 9,958 | 7,415 | 4,752 | 3,864 | 1,639 | 766 |
| GRPO 4 | 6,005 | 4,503 | 2,824 | 2,307 | 1,007 | 460 |

### Why small corrections matter

We replayed the first 60 decisions on 16 deterministic BC trajectories starting at seed 610000. Each head saw the same 960 feature vectors. The varying fraction divides the mean per-axis variance by the mean squared correction. Zero means a constant six-axis bias. Variation can encode episode phase alone, so a large fraction does not establish useful feedback.

| Final head | RMS correction in slew units | Varying fraction of squared correction |
|---|---:|---:|
| Residual PPO | 0.022382 | 0.53% |
| GRPO 1 | 0.001305 | 0.17% |
| GRPO 2 | 0.001790 | 0.09% |
| GRPO 3 | 0.000922 | 97.34% |
| GRPO 4 | 0.006339 | 97.18% |

With raw decoder features, the learned corrections were almost constant. Standardization fits a mean and standard deviation per input on all decisions of the first training batch, while the output layer is still zero. It floors each standard deviation at 0.001, clips standardized features to ±5 and freezes the statistics in the checkpoint. It uses no validation observations.

A tiny change can alter a contact, the next camera image and all subsequent commands. On the 192-seed PPO comparison, nine success labels changed but the total moved by only one. Count wins and losses on matched seeds separately.

## Validation and development

The trainer evaluates every five GRPO updates on 64 seeds beginning at 600000. It selects by full success, then one-second hold, height by step 300, pickup by step 300 and grasp. The 512 development seeds span 610000–610511. We used them for experiment decisions.

| Policy | Update | Validation / 64 | Dev grasps | Pickups | 5 cm by 300 | Hold ≥1 s | Success / 512 | Gained / lost vs BC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Frozen BC | 0 | 0 | 164 | 78 | 49 | 25 | 14 | — |
| GRPO 2 selected | 5 | 2 | 182 | 91 | 59 | 32 | 15 | 13 / 12 |
| GRPO 2 final | 50 | 1 | 173 | 86 | 60 | 23 | 10 | 9 / 13 |
| GRPO 3 selected | 30 | 3 | 170 | 83 | 57 | 28 | 16 | 12 / 10 |
| GRPO 3 final | 50 | 1 | 173 | 86 | 50 | 21 | 7 | 5 / 12 |
| GRPO 4 selected | 20 | 2 | 166 | 86 | 47 | 27 | 14 | 11 / 11 |
| GRPO 4 final | 30 | 1 | 186 | 84 | 50 | 25 | 11 | 7 / 10 |

All three final policies scored below their selected checkpoints on development. The leading selected policy gained 12 successes and lost 10 relative to BC. That two-seed margin was the reason to run a larger, independent test. We fixed the primary comparison before seeing its results.

### Inference controls

Parallel validation used to shrink inference batches as episodes ended. It also resized RGB in the parent process, giving a different memory layout from the training workers. We now resize in the workers, keep CHW arrays contiguous and pad the inference batch to 16 with discarded predictions. The standalone evaluator freezes parameters to match the BC base in the residual policy. A CUDA input probe measured a maximum output difference of 1.79e-7 before aligning the gradient flags and zero afterward.

The zero-correction baseline scored 2/64 under the earlier validation path and 0/64 under the revised path. Treat those traces separately. An initial standalone BC development pass produced 12/512. After freezing the weights it gave 14/512, and all fields of all 64 prefix episodes matched the zero-residual replay. Only the aligned result is used in the comparison. A separate replay of the first 64 held-out seeds on GRPO 3 at update 30 reproduced every episode field exactly. The final GPU replay ended at 08:59:47 Hong Kong time. A single-episode console or a different GPU can still follow a different trajectory.

## Reproduction and artifacts

Use this experiment branch and the [training runbook](runbook.md). The BC file is `runs/lift-chunk-bc-v1-s42/best.pt`, with its matching `dataset.json`. Its SHA-256 is `8e2c4203af057d7bfcb1a83ab96b1316918e37773b965702df216218aba91e4e`. Runs used PyTorch 2.9.0+cu128. The original GRPO 2 trainer started in the shared checkout with pending changes captured in commit `11af53b`. The standardized trainer is in `6c5fd37` and the aligned evaluator in `e6f6748`.

The run numbers correspond to directories such as `runs/lift-chunk-grpo-v3-s42/`. They are separate from actor serialization versions. On this branch, v2 actors are chunk BC, v3 actors add a raw residual head and v4 actors add a standardized head. Use this branch to load those checkpoints.

Reproduce run 3 in a fresh output directory after running the residual PPO pilot. For run 2 omit standardization. For run 4 change the update count to 30 and add `grpo.actor_learning_rate=0.00003`. All other overrides stay the same. The current evaluator uses the revised protocol.

```sh
export PYTHONPATH=src
.venv/bin/python scripts/train_grpo.py --task lift --device cuda --seed 42 \
  --bc-checkpoint runs/lift-chunk-bc-v1-s42/best.pt --output runs/lift-grpo-reproduction \
  grpo.updates=50 grpo.groups_per_update=64 grpo.curriculum_groups=32 \
  grpo.curriculum_episodes=runs/lift-chunk-ppo-v1-s42/episodes.jsonl \
  grpo.curriculum_criterion=height_crossing grpo.standardize_features=true

.venv/bin/python scripts/evaluate_policy.py --device cuda --workers 16 \
  --checkpoint runs/lift-grpo-reproduction/best.pt --episodes 512 --seed-start 610000 \
  --output runs/lift-grpo-reproduction/development.json
```

To reproduce the held-out protocol for these frozen choices, use `--episodes 2048 --seed-start 700000 --workers 16` and each listed `best.pt`. Keep development and test output files separate. The full branch test run passed 74 tests and skipped one optional serial test because the leader SDK was absent. The saved head in each of the five final policies matched its resume checkpoint.

The laptop retains `episodes.jsonl`, `metrics.jsonl`, `training.pt`, `best.pt`, `latest.pt`, validation reports and the curriculum for each run. Local paired reports are under `runs/lift-rl-20261214/{dev,test,legacy}/`. The [compact results](rl-results.json) include the successful seed IDs and checkpoint hashes. Keep these test seeds out of subsequent model selection.
