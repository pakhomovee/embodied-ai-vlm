# Measured motor coverage for the original expert and uncapped student

[Identical-command replay](DAgger-identical-commands.md) tests the stress range on the same inputs in both simulators. The closed-loop measurements below use each simulator’s own policy trajectories.

Fresh DAgger rollouts use the original training simulator, its moderate domain randomization and three motor conditions. Every reference uses actor 0, direct follower angles, the training gripper and physical servos with calibrated RGB in `256cc90`. The parent checkpoint generates both the training data and the matched reference. The second comparison uses the newly trained checkpoint on the same 11 starts.

For each task and joint, compare the 95th percentile of absolute residuals in degrees. The residual is the measured joint angle at tick t minus the command issued four ticks earlier. Bias is one median residual per episode and arm. Tracking uses every valid tick. Change uses consecutive residual differences. Durations are capped at 10, 13 and 45 seconds for Lift, Stack and Sort. Both arms contribute to Sort.

| Round | Reference actor | Stress ≥1× | Stress ≥2× | Pooled ≥1× | Smallest stress ratio | Clipped targets |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 9 (parent) | 45/45 | 40/45 | 44/45 | 1.15× | 1.432% |
| 10 | 10 (trained) | 45/45 | 40/45 | 43/45 | 1.19× | 1.432% |
| 11 | 10 (parent) | 45/45 | 41/45 | 43/45 | 1.12× | 1.299% |
| 11 | 11 (trained) | 45/45 | 40/45 | 44/45 | 1.39× | 1.299% |
| 12 | 11 (parent) | 45/45 | 42/45 | 44/45 | 1.38× | 1.180% |
| 12 | 12 (trained) | 45/45 | 42/45 | 44/45 | 1.29× | 1.180% |
| 13 | 12 (parent) | 45/45 | 40/45 | 44/45 | 1.20× | 1.249% |
| 13 | 13 (trained) | 45/45 | 40/45 | 45/45 | 1.51× | 1.249% |
| 14 | 13 (parent) | 45/45 | 40/45 | 45/45 | 1.53× | 1.241% |
| 14 | 14 (trained) | 45/45 | 39/45 | 45/45 | 1.57× | 1.241% |
| 15 | 14 (parent) | 45/45 | 39/45 | 45/45 | 1.43× | 1.475% |
| 15 | 15 (trained) | 45/45 | 38/45 | 45/45 | 1.60× | 1.475% |
| 16 | 15 (parent) | 45/45 | 37/45 | 45/45 | 1.66× | 1.504% |
| 16 | 16 (trained) | 45/45 | 39/45 | 45/45 | 1.49× | 1.504% |
| 17 | 16 (parent) | 45/45 | 39/45 | 45/45 | 1.42× | 1.492% |
| 17 | 17 (trained) | 45/45 | 38/45 | 45/45 | 1.64× | 1.492% |
| 18 | 17 (parent) | 45/45 | 37/45 | 44/45 | 1.61× | 1.309% |
| 18 | 18 (trained) | 45/45 | 42/45 | 45/45 | 1.81× | 1.309% |
| 19 | 18 (parent) | 45/45 | 42/45 | 45/45 | 1.80× | 1.685% |
| 19 | 19 (trained) | 45/45 | 40/45 | 45/45 | 1.68× | 1.685% |
| 20 | 19 (parent) | 45/45 | 39/45 | 45/45 | 1.66× | 1.565% |
| 20 | 20 (trained) | 45/45 | 39/45 | 44/45 | 1.30× | 1.565% |
| 21 | 20 (parent) | 45/45 | 38/45 | 44/45 | 1.22× | 1.453% |
| 21 | 21 (trained) | 45/45 | 44/45 | 45/45 | 1.95× | 1.453% |
| 22 | 21 (parent) | 45/45 | 43/45 | 45/45 | 1.89× | 1.442% |
| 22 | 22 (trained) | 45/45 | 37/45 | 45/45 | 1.68× | 1.442% |
| 23 | 22 (parent) | 45/45 | 39/45 | 45/45 | 1.75× | 1.312% |
| 23 | 23 (trained) | 45/45 | 40/45 | 44/45 | 1.58× | 1.312% |
| 24 | 23 (parent) | 45/45 | 38/45 | 44/45 | 1.39× | 1.245% |
| 24 | 24 (trained) | 45/45 | 40/45 | 44/45 | 1.44× | 1.245% |
| 25 | 24 (parent) | 45/45 | 41/45 | 45/45 | 1.45× | 1.727% |
| 25 | 25 (trained) | 45/45 | 40/45 | 44/45 | 1.19× | 1.727% |
| 26 | 25 (parent) | 45/45 | 42/45 | 44/45 | 1.20× | 1.847% |
| 26 | 26 (trained) | 45/45 | 39/45 | 45/45 | 1.54× | 1.847% |
| 27 | 26 (parent) | 45/45 | 40/45 | 45/45 | 1.53× | 1.431% |
| 27 | 27 (trained) | 45/45 | 42/45 | 45/45 | 1.40× | 1.431% |
| 28 | 27 (parent) | 45/45 | 42/45 | 45/45 | 1.38× | 1.609% |
| 28 | 28 (trained) | 45/45 | 39/45 | 45/45 | 1.44× | 1.609% |
| 29 | 28 (parent) | 45/45 | 39/45 | 45/45 | 1.49× | 1.520% |
| 29 | 29 (trained) | 45/45 | 41/45 | 45/45 | 1.43× | 1.520% |
| 30 | 29 (parent) | 45/45 | 40/45 | 45/45 | 1.40× | 1.594% |
| 30 | 30 (trained) | 45/45 | 41/45 | 45/45 | 1.61× | 1.594% |
| 31 | 30 (parent) | 45/45 | 40/45 | 45/45 | 1.52× | 1.625% |
| 31 | 31 (trained) | 45/45 | 42/45 | 44/45 | 1.13× | 1.625% |
| 32 | 31 (parent) | 45/45 | 42/45 | 44/45 | 1.15× | 1.502% |
| 32 | 32 (trained) | 45/45 | 36/45 | 44/45 | 1.37× | 1.502% |
| 33 | 32 (parent) | 45/45 | 37/45 | 42/45 | 1.31× | 1.488% |
| 33 | 33 (trained) | 44/45 | 39/45 | 43/45 | 0.57× | 1.488% |
| 34 | 33 (parent) | 44/45 | 39/45 | 43/45 | 0.62× | 1.734% |
| 34 | 34 (trained) | 45/45 | 42/45 | 45/45 | 1.55× | 1.734% |
| 35 | 34 (parent) | 45/45 | 42/45 | 45/45 | 1.58× | 1.668% |
| 35 | 35 (trained) | 45/45 | 42/45 | 45/45 | 1.53× | 1.668% |
| 36 | 35 (parent) | 45/45 | 42/45 | 45/45 | 1.49× | 1.544% |
| 36 | 36 (trained) | 45/45 | 39/45 | 44/45 | 1.32× | 1.544% |
| 37 | 36 (parent) | 45/45 | 39/45 | 44/45 | 1.23× | 1.731% |
| 37 | 37 (trained) | 45/45 | 42/45 | 45/45 | 1.57× | 1.731% |
| 38 | 37 (parent) | 45/45 | 42/45 | 45/45 | 1.62× | 1.629% |
| 38 | 38 (trained) | 45/45 | 40/45 | 45/45 | 1.48× | 1.629% |
| 39 | 38 (parent) | 45/45 | 40/45 | 45/45 | 1.40× | 1.365% |
| 39 | 39 (trained) | 45/45 | 39/45 | 44/45 | 1.01× | 1.365% |
| 40 | 39 (parent) | 45/45 | 40/45 | 43/45 | 1.06× | 1.739% |
| 40 | 40 (trained) | 45/45 | 41/45 | 45/45 | 1.65× | 1.739% |
| 41 | 40 (parent) | 45/45 | 41/45 | 45/45 | 1.59× | 1.836% |
| 41 | 41 (trained) | 45/45 | 41/45 | 45/45 | 1.56× | 1.836% |
| 42 | 41 (parent) | 45/45 | 41/45 | 45/45 | 1.61× | 1.842% |
| 42 | 42 (trained) | 45/45 | 41/45 | 45/45 | 1.62× | 1.842% |
| 43 | 42 (parent) | 45/45 | 42/45 | 45/45 | 1.67× | 1.854% |
| 43 | 43 (trained) | 45/45 | 42/45 | 45/45 | 1.82× | 1.854% |
| 44 | 43 (parent) | 45/45 | 42/45 | 45/45 | 1.76× | 1.736% |
| 44 | 44 (trained) | 45/45 | 40/45 | 44/45 | 1.30× | 1.736% |
| 45 | 44 (parent) | 45/45 | 39/45 | 44/45 | 1.35× | 1.802% |
| 45 | 45 (trained) | 45/45 | 39/45 | 43/45 | 1.14× | 1.802% |
| 46 | 45 (parent) | 45/45 | 39/45 | 43/45 | 1.04× | 1.791% |
| 46 | 46 (trained) | 45/45 | 38/45 | 45/45 | 1.53× | 1.791% |
| 47 | 46 (parent) | 45/45 | 39/45 | 45/45 | 1.56× | 1.780% |
| 47 | 47 (trained) | 45/45 | 41/45 | 45/45 | 1.43× | 1.780% |
| 48 | 47 (parent) | 45/45 | 40/45 | 44/45 | 1.40× | 2.124% |
| 48 | 48 (trained) | 45/45 | 39/45 | 44/45 | 1.14× | 2.124% |
| 49 | 48 (parent) | 45/45 | 39/45 | 44/45 | 1.08× | 1.567% |
| 49 | 49 (trained) | 45/45 | 44/45 | 45/45 | 1.79× | 1.567% |
| 50 | 49 (parent) | 45/45 | 44/45 | 45/45 | 1.86× | 1.627% |
| 50 | 50 (trained) | 44/45 | 39/45 | 44/45 | 0.92× | 1.627% |
| 51 | 50 (parent) | 44/45 | 39/45 | 44/45 | 0.87× | 1.830% |
| 51 | 51 (trained) | 45/45 | 42/45 | 45/45 | 1.60× | 1.830% |
| 52 | 51 (parent) | 45/45 | 42/45 | 45/45 | 1.57× | 1.683% |
| 52 | 52 (trained) | 45/45 | 40/45 | 44/45 | 1.27× | 1.683% |
| 53 | 52 (parent) | 45/45 | 40/45 | 44/45 | 1.29× | 2.060% |
| 53 | 53 (trained) | 45/45 | 39/45 | 45/45 | 1.61× | 2.060% |
| 54 | 53 (parent) | 45/45 | 39/45 | 45/45 | 1.57× | 1.843% |
| 54 | 54 (trained) | 45/45 | 43/45 | 45/45 | 1.79× | 1.843% |
| 55 | 54 (parent) | 45/45 | 43/45 | 45/45 | 1.72× | 2.246% |
| 55 | 55 (trained) | 45/45 | 41/45 | 45/45 | 1.70× | 2.246% |
| 56 | 55 (parent) | 45/45 | 41/45 | 45/45 | 1.71× | 1.724% |
| 56 | 56 (trained) | 45/45 | 40/45 | 45/45 | 1.70× | 1.724% |
| 57 | 56 (parent) | 45/45 | 40/45 | 45/45 | 1.74× | 2.148% |
| 57 | 57 (trained) | 45/45 | 40/45 | 45/45 | 1.34× | 2.148% |
| 58 | 57 (parent) | 45/45 | 40/45 | 45/45 | 1.34× | 1.995% |
| 58 | 58 (trained) | 45/45 | 39/45 | 44/45 | 1.23× | 1.995% |
| 59 | 58 (parent) | 45/45 | 40/45 | 44/45 | 1.26× | 2.099% |
| 59 | 59 (trained) | 45/45 | 40/45 | 45/45 | 1.52× | 2.099% |

Round 59 coverage was computed after the stop from stored training and evaluation traces. [Per-round CSVs and summaries](../reports/coverage) cover rounds 10–59.

## Round 59 in detail

The latest arm delays span 0.97–1.53 ticks across joints. Training sampled integer delays [0, 1, 2, 3, 4]. Its shared episode delay cannot reproduce fractional per-joint timing exactly.

### Reference from actor 58 (parent)

Smallest stress margin was 1.26× for lift shoulder pan change. Training contained the entire signed range in 45/45 comparisons. The least-covered comparison contained 100.00% of reference samples.

| Task | Metric | Worst joint | Physical P95 (°) | Stress P95 (°) | Ratio |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.37 | 7.51 | 3.17× |
| Lift | tracking | elbow | 6.43 | 11.99 | 1.86× |
| Lift | change | shoulder pan | 1.01 | 1.27 | 1.26× |
| Stack | bias | elbow | 2.17 | 7.37 | 3.39× |
| Stack | tracking | shoulder lift | 5.14 | 13.60 | 2.65× |
| Stack | change | shoulder pan | 0.96 | 1.51 | 1.57× |
| Sort | bias | shoulder lift | 5.04 | 9.88 | 1.96× |
| Sort | tracking | shoulder lift | 7.32 | 14.93 | 2.04× |
| Sort | change | shoulder lift | 1.24 | 2.66 | 2.14× |

[All comparisons for actor 58](../reports/coverage/physical-coverage-0059-parent.csv)

### Reference from actor 59 (trained)

Smallest stress margin was 1.52× for sort shoulder lift bias. Training contained the entire signed range in 45/45 comparisons. The least-covered comparison contained 100.00% of reference samples.

| Task | Metric | Worst joint | Physical P95 (°) | Stress P95 (°) | Ratio |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.56 | 7.51 | 2.93× |
| Lift | tracking | elbow | 7.53 | 11.99 | 1.59× |
| Lift | change | shoulder pan | 0.66 | 1.27 | 1.91× |
| Stack | bias | elbow | 2.48 | 7.37 | 2.97× |
| Stack | tracking | shoulder lift | 5.31 | 13.60 | 2.56× |
| Stack | change | shoulder pan | 0.77 | 1.51 | 1.96× |
| Sort | bias | shoulder lift | 6.51 | 9.88 | 1.52× |
| Sort | tracking | shoulder lift | 9.20 | 14.93 | 1.62× |
| Sort | change | shoulder pan | 0.62 | 1.28 | 2.05× |

[All comparisons for actor 59](../reports/coverage/physical-coverage-0059-trained.csv)

The stress condition accounts for 20% of base episodes. The pooled measure also includes the 30% clean and 50% moderate shares, weighted by sample count. A 2× margin is a target for the stress condition. Matching the size of the residuals does not establish a match to their time dependence, contact behavior, gripper response or camera appearance. These are small, repeated simulator checks.
