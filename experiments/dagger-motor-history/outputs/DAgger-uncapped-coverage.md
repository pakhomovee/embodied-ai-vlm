# Measured motor coverage for the uncapped run

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

[Identical-command replay](DAgger-identical-commands.md) tests the stress range on the same inputs in both simulators. The closed-loop measurements below use each simulator’s own policy trajectories.

Fresh DAgger rollouts use the original training simulator, its moderate domain randomization and three motor conditions. Every reference uses the physical servos and calibrated RGB in `256cc90`. The parent checkpoint generates both the training data and the matched reference. The second comparison uses the newly trained checkpoint on the same 11 starts.

For each task and joint, compare the 95th percentile of absolute residuals in degrees. The residual is the measured joint angle at tick t minus the command issued four ticks earlier. Bias is one median residual per episode and arm. Tracking uses every valid tick. Change uses consecutive residual differences. Durations are capped at 10, 13 and 45 seconds for Lift, Stack and Sort. Both arms contribute to Sort.

| Round | Reference actor | Stress ≥1× | Stress ≥2× | Pooled ≥1× | Smallest stress ratio | Clipped targets |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 9 (parent) | 45/45 | 41/45 | 44/45 | 1.18× | 1.432% |
| 10 | 10 (trained) | 45/45 | 38/45 | 44/45 | 1.13× | 1.432% |

## Round 10 in detail

The latest arm delays span 0.97–1.53 ticks across joints. Training sampled integer delays [0, 1, 2, 3, 4]. Its shared episode delay cannot reproduce fractional per-joint timing exactly.

### Reference from actor 9 (parent)

Smallest stress margin was 1.18× for lift shoulder lift change. Training contained the entire signed range in 45/45 comparisons. The least-covered comparison contained 100.00% of reference samples.

| Task | Metric | Worst joint | Physical P95 (°) | Stress P95 (°) | Ratio |
|---|---|---|---:|---:|---:|
| Lift | bias | shoulder pan | 0.87 | 2.87 | 3.29× |
| Lift | tracking | elbow | 3.74 | 12.98 | 3.47× |
| Lift | change | shoulder lift | 2.93 | 3.45 | 1.18× |
| Stack | bias | elbow | 2.06 | 7.73 | 3.75× |
| Stack | tracking | shoulder lift | 5.23 | 14.52 | 2.78× |
| Stack | change | shoulder pan | 0.91 | 1.77 | 1.94× |
| Sort | bias | shoulder lift | 4.38 | 8.64 | 1.97× |
| Sort | tracking | shoulder lift | 6.08 | 13.19 | 2.17× |
| Sort | change | wrist flex | 0.90 | 1.99 | 2.22× |

[All comparisons for actor 9](../reports/historical/uncapped/physical-coverage-0010-parent.csv)

### Reference from actor 10 (trained)

Smallest stress margin was 1.13× for lift shoulder lift change. Training contained the entire signed range in 45/45 comparisons. The least-covered comparison contained 100.00% of reference samples.

| Task | Metric | Worst joint | Physical P95 (°) | Stress P95 (°) | Ratio |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.04 | 6.87 | 3.37× |
| Lift | tracking | elbow | 6.06 | 12.98 | 2.14× |
| Lift | change | shoulder lift | 3.05 | 3.45 | 1.13× |
| Stack | bias | shoulder lift | 4.91 | 9.26 | 1.89× |
| Stack | tracking | shoulder lift | 7.27 | 14.52 | 2.00× |
| Stack | change | shoulder pan | 0.85 | 1.77 | 2.08× |
| Sort | bias | elbow | 3.15 | 7.68 | 2.44× |
| Sort | tracking | shoulder lift | 6.76 | 13.19 | 1.95× |
| Sort | change | elbow | 2.11 | 3.55 | 1.68× |

[All comparisons for actor 10](../reports/historical/uncapped/physical-coverage-0010-trained.csv)

The stress condition accounts for 20% of base episodes. The pooled measure also includes the 30% clean and 50% moderate shares, weighted by sample count. A 2× margin is a target for the stress condition. Matching the size of the residuals does not establish a match to their time dependence, contact behavior, gripper response or camera appearance. These are small, repeated simulator checks.
