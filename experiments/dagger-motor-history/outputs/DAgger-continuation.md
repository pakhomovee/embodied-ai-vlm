# DAgger continuation

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

Checked through round 22 on 29 Dec 2026 at 21:59 HKT. [Live status](DAgger-canonical.md) · [Original four-hour results](DAgger-4h-results.md)

**Best on the fixed starts** · Round 9 · **7/11** · Lift 5/5 · Stack 2/3 · Sort 0/3

**Latest checked** · Round 22 · **1/11** · Lift 1/5 · Stack 0/3 · Sort 0/3

The best checkpoint is the earliest with the highest total on the same 11 starts. Each round uses the physical servos and calibrated cameras in simulator `256cc90`. Repeated starts measure progress and can favor a checkpoint by chance. They do not measure real-robot performance.

**Since round 13** · 9 completed rounds · 5,454 fresh episodes · 108,000 new decisions · 14,109 updates · 686,976 replay draws

The runner continued from round 13 with its optimizer state and the replay accumulated since round 1. Each round adds 12,000 distinct decisions and 12,000 prioritized repeats. All replay draws matched earlier rounds in this run. Training uses the original moderate simulator with extra motor randomization. All checks use one actor with external correction off.

## Same 11 starts

| Checkpoint | Lift | Stack | Sort | Total |
|---|---:|---:|---:|---:|
| Round 0 | 0/5 | 0/3 | 0/3 | **0/11** |
| Round 9 | 5/5 | 2/3 | 0/3 | **7/11** |
| Round 13 | 4/5 | 0/3 | 1/3 | **5/11** |
| Round 14 | 4/5 | 1/3 | 2/3 | **7/11** |
| Round 22 | 1/5 | 0/3 | 0/3 | **1/11** |

Averages below count repeated tests on the same starts. The number of distinct starts stays at 11.

- Round 9–13 averaged 5.8/11. Lift 23/25 · Stack 3/15 · Sort 3/15.
- Round 18–22 averaged 1.6/11. Lift 7/25 · Stack 0/15 · Sort 1/15.

## Which starts improved?

Within each row, the counts show how many checkpoints succeeded on each fixed start. The last row can contain fewer than five checkpoints. The same start can succeed in one round and fail in the next.

| Rounds | Lift 0 · 13 · 16 · 28 · 35 | Stack 22 · 37 · 75 | Sort 4 · 36 · 93 | Mean score |
|---|---|---|---|---:|
| 9–13 | 5 · 5 · 4 · 5 · 4 | 1 · 1 · 1 | 0 · 0 · 3 | 5.8/11 |
| 14–18 | 5 · 5 · 3 · 4 · 0 | 1 · 0 · 0 | 0 · 2 · 3 | 4.6/11 |
| 19–22 | 2 · 2 · 0 · 1 · 0 | 0 · 0 · 0 | 0 · 0 · 0 | 1.2/11 |

[Failures by start](DAgger-continuation-starts.csv) counts missed grasps separately. A failed Sort trial can lack both grasps.

## Shoulder lift on the approach

The table compares the first 50 ticks (1.67 s) on each fixed start. Each arm can change its shoulder target by up to 4° per tick. The first five commands share one prediction with empty command history. The 14 arm trajectories come from 11 starts, including both arms in Sort. The ticks are correlated.

| Round | At limit, first 5 | At limit, first 50 | Measured travel | Net displacement | Mean tracking error |
|---|---:|---:|---:|---:|---:|
| 0 | 4/70 | 42/700 (6.0%) | 82.8° | 82.6° | 4.5° |
| 9 | 13/70 | 107/700 (15.3%) | 84.1° | 74.8° | 4.6° |
| 13 | 26/70 | 137/700 (19.6%) | 88.7° | 80.4° | 4.9° |
| 14 | 25/70 | 151/700 (21.6%) | 91.0° | 81.7° | 5.1° |
| 20 | 63/70 | 370/700 (52.9%) | 101.7° | 96.2° | 8.0° |
| 22 | 65/70 | 394/700 (56.3%) | 105.6° | 101.6° | 9.2° |

[Per-arm measurements](DAgger-continuation-shoulder.csv) use absolute displacement and the absolute difference between each requested target and the reading one tick later. Values are averaged over arms. Reaching the rate limit is allowed. These measurements alone cannot establish why a trial failed.

## First prediction on identical observations

Before any of these checkpoints had trained on round 21, its collection retained 127 reset observations. They cover 153 arms with empty command history. Each checkpoint predicts five shoulder targets for each arm. The table compares those 765 targets with the same expert labels at the delay used in the training loss. The clean subset removes the extra motor disturbances and keeps the original simulator randomization.

| Round | Limited targets | Mean excess beyond limit | Error before limits | Error after limits | After limits, clean subset |
|---|---:|---:|---:|---:|---:|
| 0 | 41/765 | 0.05° | 2.66° | 2.58° | 1.70° |
| 9 | 161/765 | 0.33° | 2.94° | 2.75° | 2.23° |
| 14 | 312/765 | 1.22° | 4.78° | 3.66° | 3.28° |
| 20 | 703/765 | 7.07° | 13.02° | 6.15° | 6.01° |

On round 20, the local loss gradient would push 34/703 clipped predictions farther outside the limits if they could change independently. That count alone cannot explain the change in the network, whose weights are shared across all training examples. [Per-arm CPU comparison](DAgger-reset-decisions-0021.csv).

Errors are mean absolute differences in target angle. They include the sampled bias and exclude rollout noise, following the training objective. The observations were selected during collection, so this comparison describes these starts only. It measures target quality before simulation, separate from the motor tracking error above.

## During training data collection

These are the original simulator’s recorded training rollouts. Each checkpoint collected the next round. The starts change, and Lift requires three seconds of stability here. Compare rows within this table separately from the 11 fixed tests above.

Each cell lists **Lift · Stack · Sort** successes per task under the indicated extra motor noise. The original simulator’s moderate randomization applies in every column. Only the 600 base episodes per round count.

| Actors | Clean | Moderate | Stress |
|---|---|---|---|
| 9–13 | 248 · 257 · 246 out of 300 | 365 · 349 · 289 out of 500 | 0 · 53 · 90 out of 200 |
| 14–18 | 159 · 141 · 143 out of 300 | 263 · 260 · 216 out of 500 | 0 · 43 · 89 out of 200 |
| 19–21 | 35 · 9 · 4 out of 180 | 76 · 23 · 8 out of 300 | 0 · 5 · 13 out of 120 |

[Per-checkpoint collection and losses](DAgger-continuation-collection.csv) includes the mean of ten training loss summaries per checkpoint. Their underlying examples change across rounds.

## Identical saved decisions

Round 19 collected 600 base episodes for round 20. I sampled one labeled decision per episode and compared three earlier checkpoints on the same images, joints and history. None had trained on those decisions. All inputs came from round 19’s trajectories, so this check can favor how it acts.

| Actor | Gripper errors | Missed closes | False closes | Arm loss | Fixed tests |
|---|---:|---:|---:|---:|---:|
| 9 | 772/4000 (19.3%) | 370/2241 | 402/1759 | 0.0683 | 7/11 |
| 14 | 728/4000 (18.2%) | 261/2241 | 467/1759 | 0.0642 | 7/11 |
| 19 | 679/4000 (17.0%) | 253/2241 | 426/1759 | 0.0632 | 2/11 |

[Results by task and history setting](DAgger-fixed-decisions-0020.csv). Gripper errors compare the first five open or close predictions for each arm with expert labels. Adjacent predictions are correlated. Arm loss uses the normalized training objective over the valid prediction horizon. These CPU checks use full precision and take no simulator steps.

## Motor coverage

Across the matched replays from rounds 2–20, splitting Sort by arm gives 60 comparisons. The stress range reached the latest simulator’s 95th percentile in **60/60** and twice that level in **37/60**. It contained both signed extremes in 45/60. Round 2 introduced the wider shoulder range.

| Matched metric | ≥1× | ≥2× | Narrowest margin |
|---|---:|---:|---|
| Episode bias | 20/20 | 20/20 | 2.194× · Sort right shoulder lift |
| Tracking error | 20/20 | 17/20 | 1.683× · Sort left shoulder lift |
| Change per tick | 20/20 | 0/20 | 1.089× · Lift right shoulder pan |

Gripper checks through round 20 cover 6/8 comparisons at 1× across tasks, arms and two timing offsets. The smallest ratio was 0.91× for Sort right at a 1-tick offset. The five arm joints receive the extra motor randomization. The gripper uses the original simulator’s response.

Each round has 45 comparisons across tasks, arm joints and metrics. Each count shows where the stress condition covered the latest simulator’s 95th percentile. The second count uses twice that target. An empty result is pending.

| Collection round | Matched commands ≥1× | ≥2× | Closed loop ≥1× | ≥2× |
|---:|---:|---:|---:|---:|
| 13 | 45/45 | 30/45 | 43/45 | 31/45 |
| 14 | 45/45 | 30/45 | 44/45 | 30/45 |
| 15 | 45/45 | 30/45 | 44/45 | 34/45 |
| 16 | 45/45 | 29/45 | 43/45 | 32/45 |
| 17 | 45/45 | 28/45 | 40/45 | 31/45 |
| 18 | 45/45 | 26/45 | 40/45 | 27/45 |
| 19 | 44/45 | 25/45 | 35/45 | 25/45 |
| 20 | 43/45 | 24/45 | 39/45 | 24/45 |
| 21 | 43/45 | 23/45 | 39/45 | 27/45 |
| 22 | 43/45 | 22/45 | 39/45 | 31/45 |

The [matched test](DAgger-identical-commands.md) replays the same requested actions from 120 randomized stress episodes. The [closed-loop test](DAgger-physical-coverage.md) compares different trajectories using the newly trained actor on the 11 fixed starts. Neither test guarantees matching time dependence or contact behavior.

[Round data](DAgger-continuation-rounds.csv) · [Individual tests](DAgger-continuation-episodes.csv) · [Replay verification](DAgger-continuation-training-audit.csv) · [Motor conditions](DAgger-continuation-motor-draws.csv)
