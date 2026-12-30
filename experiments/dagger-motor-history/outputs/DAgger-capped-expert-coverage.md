# Measured motor coverage for the original expert and uncapped student

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

[Identical-command replay](DAgger-identical-commands.md) tests the stress range on the same inputs in both simulators. The closed-loop measurements below use each simulator’s own policy trajectories.

Fresh DAgger rollouts use the original training simulator, its moderate domain randomization and three motor conditions. Every reference uses the physical servos and calibrated RGB in `256cc90`. The parent checkpoint generates both the training data and the matched reference. The second comparison uses the newly trained checkpoint on the same 11 starts.

For each task and joint, compare the 95th percentile of absolute residuals in degrees. The residual is the measured joint angle at tick t minus the command issued four ticks earlier. Bias is one median residual per episode and arm. Tracking uses every valid tick. Change uses consecutive residual differences. Durations are capped at 10, 13 and 45 seconds for Lift, Stack and Sort. Both arms contribute to Sort.

| Round | Reference actor | Stress ≥1× | Stress ≥2× | Pooled ≥1× | Smallest stress ratio | Clipped targets |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 9 (parent) | 45/45 | 41/45 | 44/45 | 1.18× | 1.432% |
| 10 | 10 (trained) | 45/45 | 36/45 | 43/45 | 1.19× | 1.432% |
| 11 | 10 (parent) | 45/45 | 35/45 | 42/45 | 1.12× | 1.299% |
| 11 | 11 (trained) | 45/45 | 35/45 | 43/45 | 1.16× | 1.299% |
| 12 | 11 (parent) | 45/45 | 35/45 | 44/45 | 1.15× | 1.180% |
| 12 | 12 (trained) | 45/45 | 34/45 | 41/45 | 1.21× | 1.180% |
| 13 | 12 (parent) | 45/45 | 33/45 | 42/45 | 1.16× | 1.249% |
| 13 | 13 (trained) | 45/45 | 40/45 | 43/45 | 1.28× | 1.249% |

## Round 13 in detail

The latest arm delays span 0.97–1.53 ticks across joints. Training sampled integer delays [0, 1, 2, 3, 4]. Its shared episode delay cannot reproduce fractional per-joint timing exactly.

### Reference from actor 12 (parent)

Smallest stress margin was 1.16× for lift shoulder lift change. Training contained the entire signed range in 44/45 comparisons. The least-covered comparison contained 99.97% of reference samples.

| Task | Metric | Worst joint | Physical P95 (°) | Stress P95 (°) | Ratio |
|---|---|---|---:|---:|---:|
| Lift | bias | shoulder pan | 0.90 | 2.86 | 3.17× |
| Lift | tracking | elbow | 6.84 | 11.76 | 1.72× |
| Lift | change | shoulder lift | 2.65 | 3.07 | 1.16× |
| Stack | bias | shoulder lift | 5.55 | 9.21 | 1.66× |
| Stack | tracking | wrist flex | 5.70 | 6.68 | 1.17× |
| Stack | change | wrist flex | 1.87 | 2.90 | 1.55× |
| Sort | bias | elbow | 3.30 | 7.42 | 2.25× |
| Sort | tracking | shoulder lift | 6.89 | 13.13 | 1.91× |
| Sort | change | shoulder lift | 2.76 | 3.36 | 1.22× |

[All comparisons for actor 12](../reports/historical/legacy-wrapper/physical-coverage-0013-parent.csv)

### Reference from actor 13 (trained)

Smallest stress margin was 1.28× for lift shoulder lift tracking. Training contained the entire signed range in 44/45 comparisons. The least-covered comparison contained 99.99% of reference samples.

| Task | Metric | Worst joint | Physical P95 (°) | Stress P95 (°) | Ratio |
|---|---|---|---:|---:|---:|
| Lift | bias | shoulder pan | 0.76 | 2.86 | 3.75× |
| Lift | tracking | shoulder lift | 10.80 | 13.87 | 1.28× |
| Lift | change | shoulder lift | 2.19 | 3.07 | 1.40× |
| Stack | bias | elbow | 2.56 | 8.13 | 3.17× |
| Stack | tracking | shoulder lift | 5.15 | 14.24 | 2.76× |
| Stack | change | shoulder pan | 0.95 | 1.89 | 2.00× |
| Sort | bias | elbow | 3.49 | 7.42 | 2.12× |
| Sort | tracking | shoulder lift | 6.64 | 13.13 | 1.98× |
| Sort | change | shoulder pan | 0.75 | 1.56 | 2.10× |

[All comparisons for actor 13](../reports/historical/legacy-wrapper/physical-coverage-0013-trained.csv)

The stress condition accounts for 20% of base episodes. The pooled measure also includes the 30% clean and 50% moderate shares, weighted by sample count. A 2× margin is a target for the stress condition. Matching the size of the residuals does not establish a match to their time dependence, contact behavior, gripper response or camera appearance. These are small, repeated simulator checks.
