# Measured motor coverage

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

[Identical-command replay](DAgger-identical-commands.md) tests the stress range on the same inputs in both simulators. The closed-loop measurements below use each simulator’s own policy trajectories.

Fresh DAgger rollouts use the original training simulator, its moderate domain randomization and three motor conditions. Every reference uses the physical servos and calibrated RGB in `256cc90`. The parent checkpoint generates both the training data and the matched reference. The second comparison uses the newly trained checkpoint on the same 11 starts.

For each task and joint, compare the 95th percentile of absolute residuals in degrees. The residual is the measured joint angle at tick t minus the command issued four ticks earlier. Bias is one median residual per episode and arm. Tracking uses every valid tick. Change uses consecutive residual differences. Durations are capped at 10, 13 and 45 seconds for Lift, Stack and Sort. Both arms contribute to Sort.

| Round | Reference actor | Stress ≥1× | Stress ≥2× | Pooled ≥1× | Smallest stress ratio | Clipped targets |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 (parent) | 45/45 | 45/45 | 45/45 | 2.03× | 3.790% |
| 1 | 1 (trained) | 45/45 | 40/45 | 45/45 | 1.13× | 3.790% |
| 2 | 1 (parent) | 45/45 | 43/45 | 45/45 | 1.88× | 0.688% |
| 2 | 2 (trained) | 45/45 | 43/45 | 45/45 | 1.67× | 0.688% |
| 3 | 2 (parent) | 45/45 | 42/45 | 45/45 | 1.70× | 0.966% |
| 3 | 3 (trained) | 45/45 | 39/45 | 44/45 | 1.57× | 0.966% |
| 4 | 3 (parent) | 45/45 | 36/45 | 44/45 | 1.46× | 1.021% |
| 4 | 4 (trained) | 45/45 | 37/45 | 44/45 | 1.37× | 1.021% |
| 5 | 4 (parent) | 45/45 | 37/45 | 44/45 | 1.34× | 1.818% |
| 5 | 5 (trained) | 45/45 | 39/45 | 42/45 | 1.36× | 1.818% |
| 6 | 5 (parent) | 45/45 | 37/45 | 43/45 | 1.39× | 1.615% |
| 6 | 6 (trained) | 45/45 | 34/45 | 42/45 | 1.22× | 1.615% |
| 7 | 6 (parent) | 45/45 | 33/45 | 42/45 | 1.05× | 1.582% |
| 7 | 7 (trained) | 44/45 | 39/45 | 42/45 | 0.96× | 1.582% |
| 8 | 7 (parent) | 44/45 | 37/45 | 42/45 | 0.98× | 1.619% |
| 8 | 8 (trained) | 44/45 | 34/45 | 43/45 | 0.79× | 1.619% |
| 9 | 8 (parent) | 44/45 | 34/45 | 44/45 | 0.78× | 1.539% |
| 9 | 9 (trained) | 45/45 | 41/45 | 44/45 | 1.24× | 1.539% |
| 10 | 9 (parent) | 45/45 | 41/45 | 44/45 | 1.23× | 1.592% |
| 10 | 10 (trained) | 45/45 | 36/45 | 44/45 | 1.14× | 1.592% |
| 11 | 10 (parent) | 45/45 | 37/45 | 44/45 | 1.16× | 1.816% |
| 11 | 11 (trained) | 43/45 | 34/45 | 43/45 | 0.91× | 1.816% |
| 12 | 11 (parent) | 43/45 | 32/45 | 43/45 | 0.96× | 1.572% |
| 12 | 12 (trained) | 42/45 | 25/45 | 38/45 | 0.82× | 1.572% |
| 13 | 12 (parent) | 42/45 | 23/45 | 36/45 | 0.72× | 1.459% |
| 13 | 13 (trained) | 43/45 | 31/45 | 41/45 | 0.95× | 1.459% |
| 14 | 13 (parent) | 43/45 | 32/45 | 40/45 | 0.93× | 1.153% |
| 14 | 14 (trained) | 44/45 | 30/45 | 41/45 | 0.93× | 1.153% |
| 15 | 14 (parent) | 45/45 | 31/45 | 41/45 | 1.00× | 1.609% |
| 15 | 15 (trained) | 44/45 | 34/45 | 42/45 | 0.98× | 1.609% |
| 16 | 15 (parent) | 44/45 | 34/45 | 42/45 | 0.98× | 1.549% |
| 16 | 16 (trained) | 43/45 | 32/45 | 39/45 | 0.91× | 1.549% |
| 17 | 16 (parent) | 44/45 | 32/45 | 42/45 | 0.95× | 1.313% |
| 17 | 17 (trained) | 40/45 | 31/45 | 39/45 | 0.72× | 1.313% |
| 18 | 17 (parent) | 40/45 | 32/45 | 39/45 | 0.74× | 1.281% |
| 18 | 18 (trained) | 40/45 | 27/45 | 38/45 | 0.77× | 1.281% |
| 19 | 18 (parent) | 41/45 | 27/45 | 40/45 | 0.78× | 1.348% |
| 19 | 19 (trained) | 35/45 | 25/45 | 33/45 | 0.55× | 1.348% |
| 20 | 19 (parent) | 37/45 | 27/45 | 36/45 | 0.74× | 0.999% |
| 20 | 20 (trained) | 39/45 | 24/45 | 39/45 | 0.46× | 0.999% |
| 21 | 20 (parent) | 41/45 | 26/45 | 39/45 | 0.47× | 1.714% |
| 21 | 21 (trained) | 39/45 | 27/45 | 38/45 | 0.70× | 1.714% |
| 22 | 21 (parent) | 40/45 | 27/45 | 41/45 | 0.68× | 1.747% |
| 22 | 22 (trained) | 39/45 | 31/45 | 40/45 | 0.63× | 1.747% |

## Round 22 in detail

The latest arm delays span 0.97–1.53 ticks across joints. Training sampled integer delays [0, 1, 2, 3, 4]. Its shared episode delay cannot reproduce fractional per-joint timing exactly.

### Reference from actor 21 (parent)

Smallest stress margin was 0.68× for stack shoulder lift bias. Training contained the entire signed range in 43/45 comparisons. The least-covered comparison contained 66.67% of reference samples.

| Task | Metric | Worst joint | Physical P95 (°) | Stress P95 (°) | Ratio |
|---|---|---|---:|---:|---:|
| Lift | bias | shoulder lift | 19.07 | 22.23 | 1.17× |
| Lift | tracking | elbow | 37.00 | 29.65 | 0.80× |
| Lift | change | shoulder lift | 3.99 | 4.02 | 1.01× |
| Stack | bias | shoulder lift | 18.43 | 12.58 | 0.68× |
| Stack | tracking | shoulder lift | 21.31 | 17.31 | 0.81× |
| Stack | change | shoulder lift | 3.99 | 4.83 | 1.21× |
| Sort | bias | shoulder lift | 16.46 | 14.82 | 0.90× |
| Sort | tracking | shoulder lift | 20.33 | 18.12 | 0.89× |
| Sort | change | shoulder lift | 3.99 | 4.47 | 1.12× |

[All comparisons for actor 21](../reports/historical/parent/physical-coverage-0022-parent.csv)

### Reference from actor 22 (trained)

Smallest stress margin was 0.63× for stack wrist flex bias. Training contained the entire signed range in 44/45 comparisons. The least-covered comparison contained 99.84% of reference samples.

| Task | Metric | Worst joint | Physical P95 (°) | Stress P95 (°) | Ratio |
|---|---|---|---:|---:|---:|
| Lift | bias | shoulder lift | 19.55 | 22.23 | 1.14× |
| Lift | tracking | shoulder lift | 21.43 | 24.07 | 1.12× |
| Lift | change | shoulder lift | 3.96 | 4.02 | 1.01× |
| Stack | bias | wrist flex | 8.81 | 5.57 | 0.63× |
| Stack | tracking | wrist flex | 11.90 | 8.91 | 0.75× |
| Stack | change | shoulder lift | 4.00 | 4.83 | 1.21× |
| Sort | bias | shoulder lift | 20.41 | 14.82 | 0.73× |
| Sort | tracking | shoulder lift | 22.75 | 18.12 | 0.80× |
| Sort | change | shoulder lift | 4.00 | 4.47 | 1.12× |

[All comparisons for actor 22](../reports/historical/parent/physical-coverage-0022-trained.csv)

The stress condition accounts for 20% of base episodes. The pooled measure also includes the 30% clean and 50% moderate shares, weighted by sample count. A 2× margin is a target for the stress condition. Matching the size of the residuals does not establish a match to their time dependence, contact behavior, gripper response or camera appearance. These are small, repeated simulator checks.
