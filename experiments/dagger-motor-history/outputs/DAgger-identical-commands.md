# Identical-command replay

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

Each comparison uses all 120 stress starts from one fresh round. The latest physical servos receive the original student’s commands before the extra perturbations. Both simulators start from the same measured five-joint angles and object XY and yaw. Compare only their common prefix, with the 10, 13 and 45 second evaluation limits. The latest simulator runs open loop without rendering. The results never enter the replay buffer.

P95 means the 95th percentile of absolute error. Each ratio divides the training P95 by the latest physical P95, using the [same four-tick reference](DAgger-physical-coverage.md) in both. A ratio of 1 covers the measured P95. The desired margin is 2.

| Round | Episodes | Paired commands | ≥1× | ≥2× | Minimum | Entire signed range |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 120 | 81,552 | 44/45 | 24/45 | 0.97× | 43/45 |
| 2 | 120 | 80,320 | 45/45 | 29/45 | 1.04× | 43/45 |
| 3 | 120 | 78,011 | 45/45 | 28/45 | 1.10× | 44/45 |
| 4 | 120 | 78,928 | 45/45 | 30/45 | 1.06× | 43/45 |
| 5 | 120 | 73,617 | 45/45 | 30/45 | 1.09× | 45/45 |
| 6 | 120 | 75,804 | 45/45 | 30/45 | 1.11× | 43/45 |
| 7 | 120 | 72,316 | 45/45 | 29/45 | 1.09× | 44/45 |
| 8 | 120 | 74,394 | 45/45 | 30/45 | 1.06× | 41/45 |
| 9 | 120 | 68,778 | 45/45 | 30/45 | 1.06× | 43/45 |
| 10 | 120 | 63,420 | 45/45 | 30/45 | 1.07× | 43/45 |
| 11 | 120 | 64,743 | 45/45 | 30/45 | 1.09× | 43/45 |
| 12 | 120 | 67,088 | 45/45 | 30/45 | 1.09× | 42/45 |
| 13 | 120 | 61,449 | 45/45 | 30/45 | 1.07× | 44/45 |
| 14 | 120 | 52,515 | 45/45 | 30/45 | 1.08× | 42/45 |
| 15 | 120 | 61,689 | 45/45 | 30/45 | 1.09× | 45/45 |
| 16 | 120 | 62,212 | 45/45 | 29/45 | 1.10× | 42/45 |
| 17 | 120 | 61,381 | 45/45 | 28/45 | 1.07× | 40/45 |
| 18 | 120 | 63,471 | 45/45 | 26/45 | 1.05× | 38/45 |
| 19 | 120 | 68,699 | 44/45 | 25/45 | 0.98× | 40/45 |
| 20 | 120 | 75,117 | 43/45 | 24/45 | 0.90× | 32/45 |
| 21 | 120 | 79,190 | 43/45 | 23/45 | 0.87× | 34/45 |
| 22 | 120 | 79,036 | 43/45 | 22/45 | 0.83× | 34/45 |

## Round 1

Maximum initial arm angle discrepancy was 0.00001°. The latest simulator terminated early in 2 pairs. The smallest fraction of signed latest values inside the measured training range was 97.50%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | shoulder lift | 2.94 | 4.38 | 1.49× |
| Lift | tracking | shoulder lift | 5.75 | 9.98 | 1.74× |
| Lift | change | shoulder pan | 1.87 | 2.01 | 1.07× |
| Stack | bias | shoulder lift | 3.08 | 3.63 | 1.18× |
| Stack | tracking | shoulder lift | 6.17 | 10.63 | 1.72× |
| Stack | change | shoulder pan | 2.06 | 2.24 | 1.09× |
| Sort | bias | shoulder lift | 4.13 | 4.02 | 0.97× |
| Sort | tracking | shoulder lift | 6.70 | 8.96 | 1.34× |
| Sort | change | shoulder pan | 1.98 | 2.15 | 1.09× |

[Per-joint data](../reports/historical/parent/identical-commands-0001.csv)

## Round 2

Maximum initial arm angle discrepancy was 0.00002°. The latest simulator terminated early in 7 pairs. The smallest fraction of signed latest values inside the measured training range was 99.91%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.94 | 6.86 | 2.34× |
| Lift | tracking | shoulder lift | 5.84 | 14.04 | 2.41× |
| Lift | change | shoulder pan | 1.55 | 1.62 | 1.04× |
| Stack | bias | elbow | 2.77 | 7.78 | 2.80× |
| Stack | tracking | shoulder lift | 6.69 | 14.07 | 2.10× |
| Stack | change | shoulder pan | 1.79 | 2.05 | 1.15× |
| Sort | bias | shoulder lift | 4.24 | 8.83 | 2.08× |
| Sort | tracking | shoulder lift | 6.84 | 12.83 | 1.88× |
| Sort | change | shoulder pan | 1.94 | 2.16 | 1.11× |

[Per-joint data](../reports/historical/parent/identical-commands-0002.csv)

## Round 3

Maximum initial arm angle discrepancy was 0.00002°. The latest simulator terminated early in 9 pairs. The smallest fraction of signed latest values inside the measured training range was 99.99%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.74 | 7.19 | 2.62× |
| Lift | tracking | shoulder lift | 5.36 | 12.65 | 2.36× |
| Lift | change | shoulder pan | 1.40 | 1.54 | 1.10× |
| Stack | bias | shoulder lift | 3.49 | 8.59 | 2.46× |
| Stack | tracking | shoulder lift | 6.45 | 12.89 | 2.00× |
| Stack | change | shoulder pan | 1.66 | 1.93 | 1.16× |
| Sort | bias | elbow | 3.07 | 6.78 | 2.21× |
| Sort | tracking | shoulder lift | 6.60 | 12.76 | 1.94× |
| Sort | change | shoulder pan | 1.76 | 1.96 | 1.11× |

[Per-joint data](../reports/historical/parent/identical-commands-0003.csv)

## Round 4

Maximum initial arm angle discrepancy was 0.00001°. The latest simulator terminated early in 9 pairs. The smallest fraction of signed latest values inside the measured training range was 99.99%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.84 | 6.95 | 2.45× |
| Lift | tracking | elbow | 4.67 | 12.02 | 2.57× |
| Lift | change | shoulder pan | 1.45 | 1.54 | 1.06× |
| Stack | bias | elbow | 2.76 | 7.04 | 2.55× |
| Stack | tracking | shoulder lift | 6.06 | 13.42 | 2.21× |
| Stack | change | shoulder pan | 1.45 | 1.80 | 1.24× |
| Sort | bias | shoulder lift | 4.06 | 9.45 | 2.33× |
| Sort | tracking | shoulder lift | 6.39 | 13.42 | 2.10× |
| Sort | change | shoulder pan | 1.68 | 1.80 | 1.07× |

[Per-joint data](../reports/historical/parent/identical-commands-0004.csv)

## Round 5

Maximum initial arm angle discrepancy was 0.00002°. The latest simulator terminated early in 15 pairs. The smallest fraction of signed latest values inside the measured training range was 100.00%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.48 | 7.98 | 3.22× |
| Lift | tracking | elbow | 4.62 | 11.94 | 2.59× |
| Lift | change | shoulder pan | 1.50 | 1.63 | 1.09× |
| Stack | bias | shoulder lift | 3.32 | 8.37 | 2.52× |
| Stack | tracking | shoulder lift | 6.07 | 13.49 | 2.22× |
| Stack | change | shoulder pan | 1.65 | 2.00 | 1.22× |
| Sort | bias | shoulder lift | 4.40 | 9.09 | 2.06× |
| Sort | tracking | shoulder lift | 6.64 | 13.63 | 2.05× |
| Sort | change | shoulder pan | 1.57 | 1.74 | 1.11× |

[Per-joint data](../reports/historical/parent/identical-commands-0005.csv)

## Round 6

Maximum initial arm angle discrepancy was 0.00001°. The latest simulator terminated early in 16 pairs. The smallest fraction of signed latest values inside the measured training range was 99.99%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.61 | 7.51 | 2.88× |
| Lift | tracking | shoulder lift | 4.82 | 14.20 | 2.94× |
| Lift | change | shoulder pan | 1.44 | 1.62 | 1.13× |
| Stack | bias | shoulder lift | 3.22 | 8.59 | 2.67× |
| Stack | tracking | shoulder lift | 6.34 | 13.37 | 2.11× |
| Stack | change | shoulder pan | 1.51 | 1.83 | 1.21× |
| Sort | bias | shoulder lift | 3.90 | 9.21 | 2.36× |
| Sort | tracking | shoulder lift | 6.56 | 13.16 | 2.01× |
| Sort | change | shoulder pan | 1.45 | 1.61 | 1.11× |

[Per-joint data](../reports/historical/parent/identical-commands-0006.csv)

## Round 7

Maximum initial arm angle discrepancy was 0.00002°. The latest simulator terminated early in 9 pairs. The smallest fraction of signed latest values inside the measured training range was 99.99%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.51 | 7.84 | 3.12× |
| Lift | tracking | elbow | 4.71 | 12.71 | 2.70× |
| Lift | change | shoulder pan | 1.52 | 1.66 | 1.09× |
| Stack | bias | elbow | 2.61 | 7.04 | 2.69× |
| Stack | tracking | shoulder lift | 5.83 | 13.36 | 2.29× |
| Stack | change | shoulder pan | 1.51 | 1.83 | 1.22× |
| Sort | bias | shoulder lift | 3.60 | 8.15 | 2.26× |
| Sort | tracking | shoulder lift | 6.42 | 12.22 | 1.90× |
| Sort | change | shoulder pan | 1.45 | 1.57 | 1.09× |

[Per-joint data](../reports/historical/parent/identical-commands-0007.csv)

## Round 8

Maximum initial arm angle discrepancy was 0.00002°. The latest simulator terminated early in 8 pairs. The smallest fraction of signed latest values inside the measured training range was 99.99%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.79 | 7.70 | 2.77× |
| Lift | tracking | elbow | 4.59 | 12.76 | 2.78× |
| Lift | change | shoulder pan | 1.47 | 1.58 | 1.07× |
| Stack | bias | shoulder lift | 3.30 | 7.49 | 2.27× |
| Stack | tracking | shoulder lift | 6.32 | 12.78 | 2.02× |
| Stack | change | shoulder pan | 1.52 | 1.81 | 1.19× |
| Sort | bias | shoulder lift | 3.59 | 9.24 | 2.57× |
| Sort | tracking | shoulder lift | 6.52 | 13.25 | 2.03× |
| Sort | change | shoulder pan | 1.57 | 1.66 | 1.06× |

[Per-joint data](../reports/historical/parent/identical-commands-0008.csv)

## Round 9

Maximum initial arm angle discrepancy was 0.00001°. The latest simulator terminated early in 11 pairs. The smallest fraction of signed latest values inside the measured training range was 99.99%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.34 | 7.81 | 3.34× |
| Lift | tracking | elbow | 4.41 | 12.32 | 2.79× |
| Lift | change | shoulder pan | 1.38 | 1.46 | 1.06× |
| Stack | bias | shoulder lift | 3.00 | 8.42 | 2.81× |
| Stack | tracking | shoulder lift | 6.06 | 13.41 | 2.21× |
| Stack | change | shoulder pan | 1.43 | 1.78 | 1.25× |
| Sort | bias | shoulder lift | 3.68 | 9.52 | 2.59× |
| Sort | tracking | shoulder lift | 6.35 | 13.55 | 2.13× |
| Sort | change | shoulder pan | 1.56 | 1.72 | 1.10× |

[Per-joint data](../reports/historical/parent/identical-commands-0009.csv)

## Round 10

Maximum initial arm angle discrepancy was 0.00002°. The latest simulator terminated early in 18 pairs. The smallest fraction of signed latest values inside the measured training range was 99.93%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.57 | 7.20 | 2.80× |
| Lift | tracking | elbow | 4.43 | 12.49 | 2.82× |
| Lift | change | shoulder pan | 1.39 | 1.49 | 1.07× |
| Stack | bias | elbow | 2.72 | 7.30 | 2.68× |
| Stack | tracking | shoulder lift | 6.10 | 14.43 | 2.37× |
| Stack | change | shoulder pan | 1.47 | 1.75 | 1.19× |
| Sort | bias | shoulder lift | 3.50 | 8.28 | 2.36× |
| Sort | tracking | shoulder lift | 6.18 | 13.13 | 2.12× |
| Sort | change | shoulder pan | 1.49 | 1.59 | 1.07× |

[Per-joint data](../reports/historical/parent/identical-commands-0010.csv)

## Round 11

Maximum initial arm angle discrepancy was 0.00002°. The latest simulator terminated early in 13 pairs. The smallest fraction of signed latest values inside the measured training range was 99.99%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.37 | 8.52 | 3.60× |
| Lift | tracking | elbow | 4.44 | 12.77 | 2.88× |
| Lift | change | shoulder pan | 1.51 | 1.64 | 1.09× |
| Stack | bias | elbow | 2.68 | 7.66 | 2.86× |
| Stack | tracking | shoulder lift | 5.93 | 14.09 | 2.38× |
| Stack | change | shoulder pan | 1.54 | 1.84 | 1.20× |
| Sort | bias | elbow | 2.69 | 7.64 | 2.84× |
| Sort | tracking | shoulder lift | 6.15 | 13.08 | 2.13× |
| Sort | change | shoulder pan | 1.50 | 1.67 | 1.11× |

[Per-joint data](../reports/historical/parent/identical-commands-0011.csv)

## Round 12

Maximum initial arm angle discrepancy was 0.00002°. The latest simulator terminated early in 16 pairs. The smallest fraction of signed latest values inside the measured training range was 99.97%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.35 | 9.61 | 4.10× |
| Lift | tracking | elbow | 4.50 | 13.59 | 3.02× |
| Lift | change | shoulder pan | 1.51 | 1.65 | 1.09× |
| Stack | bias | shoulder lift | 3.31 | 9.13 | 2.76× |
| Stack | tracking | shoulder lift | 6.24 | 14.07 | 2.25× |
| Stack | change | shoulder pan | 1.53 | 1.87 | 1.23× |
| Sort | bias | elbow | 2.87 | 7.12 | 2.48× |
| Sort | tracking | shoulder lift | 6.61 | 13.90 | 2.10× |
| Sort | change | shoulder pan | 1.41 | 1.55 | 1.10× |

[Per-joint data](../reports/historical/parent/identical-commands-0012.csv)

## Round 13

Maximum initial arm angle discrepancy was 0.00002°. The latest simulator terminated early in 20 pairs. The smallest fraction of signed latest values inside the measured training range was 100.00%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.51 | 7.84 | 3.12× |
| Lift | tracking | elbow | 4.53 | 12.34 | 2.72× |
| Lift | change | shoulder pan | 1.50 | 1.68 | 1.12× |
| Stack | bias | shoulder lift | 3.50 | 9.85 | 2.82× |
| Stack | tracking | shoulder lift | 6.27 | 14.39 | 2.30× |
| Stack | change | shoulder pan | 1.44 | 1.78 | 1.24× |
| Sort | bias | elbow | 2.72 | 7.44 | 2.73× |
| Sort | tracking | shoulder lift | 6.14 | 13.32 | 2.17× |
| Sort | change | shoulder pan | 1.41 | 1.52 | 1.07× |

[Per-joint data](../reports/historical/parent/identical-commands-0013.csv)

## Round 14

Maximum initial arm angle discrepancy was 0.00001°. The latest simulator terminated early in 17 pairs. The smallest fraction of signed latest values inside the measured training range was 98.75%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.60 | 7.40 | 2.85× |
| Lift | tracking | elbow | 4.33 | 11.52 | 2.66× |
| Lift | change | shoulder pan | 1.41 | 1.52 | 1.08× |
| Stack | bias | elbow | 2.51 | 7.81 | 3.11× |
| Stack | tracking | shoulder lift | 6.13 | 13.78 | 2.25× |
| Stack | change | shoulder pan | 1.40 | 1.77 | 1.26× |
| Sort | bias | elbow | 2.95 | 7.97 | 2.71× |
| Sort | tracking | shoulder lift | 6.50 | 13.82 | 2.13× |
| Sort | change | shoulder pan | 1.44 | 1.64 | 1.14× |

[Per-joint data](../reports/historical/parent/identical-commands-0014.csv)

## Round 15

Maximum initial arm angle discrepancy was 0.00001°. The latest simulator terminated early in 14 pairs. The smallest fraction of signed latest values inside the measured training range was 100.00%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.28 | 7.32 | 3.21× |
| Lift | tracking | shoulder lift | 4.89 | 13.18 | 2.70× |
| Lift | change | shoulder pan | 1.38 | 1.53 | 1.11× |
| Stack | bias | shoulder lift | 2.89 | 8.16 | 2.82× |
| Stack | tracking | shoulder lift | 6.29 | 13.50 | 2.15× |
| Stack | change | shoulder pan | 1.50 | 1.71 | 1.14× |
| Sort | bias | elbow | 2.72 | 7.27 | 2.67× |
| Sort | tracking | shoulder lift | 6.33 | 13.49 | 2.13× |
| Sort | change | shoulder pan | 1.45 | 1.58 | 1.09× |

[Per-joint data](../reports/historical/parent/identical-commands-0015.csv)

## Round 16

Maximum initial arm angle discrepancy was 0.00001°. The latest simulator terminated early in 9 pairs. The smallest fraction of signed latest values inside the measured training range was 99.97%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.44 | 7.99 | 3.28× |
| Lift | tracking | shoulder lift | 5.45 | 13.70 | 2.51× |
| Lift | change | shoulder lift | 2.98 | 3.32 | 1.11× |
| Stack | bias | elbow | 2.18 | 7.12 | 3.27× |
| Stack | tracking | shoulder lift | 6.33 | 14.30 | 2.26× |
| Stack | change | shoulder pan | 1.45 | 1.73 | 1.19× |
| Sort | bias | shoulder lift | 4.11 | 9.01 | 2.19× |
| Sort | tracking | shoulder lift | 7.77 | 13.17 | 1.70× |
| Sort | change | shoulder pan | 1.39 | 1.54 | 1.10× |

[Per-joint data](../reports/historical/parent/identical-commands-0016.csv)

## Round 17

Maximum initial arm angle discrepancy was 0.00001°. The latest simulator terminated early in 8 pairs. The smallest fraction of signed latest values inside the measured training range was 99.98%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.25 | 6.65 | 2.96× |
| Lift | tracking | shoulder lift | 6.08 | 14.22 | 2.34× |
| Lift | change | shoulder pan | 1.29 | 1.42 | 1.10× |
| Stack | bias | shoulder lift | 2.93 | 9.18 | 3.13× |
| Stack | tracking | shoulder lift | 7.65 | 14.22 | 1.86× |
| Stack | change | shoulder lift | 3.66 | 4.45 | 1.22× |
| Sort | bias | shoulder lift | 3.80 | 9.37 | 2.47× |
| Sort | tracking | shoulder lift | 8.74 | 13.30 | 1.52× |
| Sort | change | shoulder pan | 1.32 | 1.42 | 1.07× |

[Per-joint data](../reports/historical/parent/identical-commands-0017.csv)

## Round 18

Maximum initial arm angle discrepancy was 0.00001°. The latest simulator terminated early in 9 pairs. The smallest fraction of signed latest values inside the measured training range was 97.50%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | elbow | 2.16 | 6.66 | 3.09× |
| Lift | tracking | shoulder lift | 6.76 | 14.44 | 2.14× |
| Lift | change | shoulder pan | 1.32 | 1.43 | 1.08× |
| Stack | bias | shoulder lift | 9.58 | 10.10 | 1.05× |
| Stack | tracking | shoulder lift | 11.56 | 14.23 | 1.23× |
| Stack | change | shoulder lift | 3.76 | 4.39 | 1.17× |
| Sort | bias | shoulder lift | 8.35 | 9.66 | 1.16× |
| Sort | tracking | shoulder lift | 11.90 | 13.66 | 1.15× |
| Sort | change | shoulder pan | 1.38 | 1.48 | 1.07× |

[Per-joint data](../reports/historical/parent/identical-commands-0018.csv)

## Round 19

Maximum initial arm angle discrepancy was 0.00001°. The latest simulator terminated early in 8 pairs. The smallest fraction of signed latest values inside the measured training range was 97.50%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | shoulder lift | 3.60 | 10.71 | 2.97× |
| Lift | tracking | shoulder lift | 8.93 | 14.72 | 1.65× |
| Lift | change | shoulder lift | 3.61 | 3.93 | 1.09× |
| Stack | bias | shoulder lift | 6.11 | 10.25 | 1.68× |
| Stack | tracking | shoulder lift | 9.69 | 14.93 | 1.54× |
| Stack | change | shoulder lift | 3.84 | 4.73 | 1.23× |
| Sort | bias | shoulder lift | 9.88 | 9.66 | 0.98× |
| Sort | tracking | shoulder lift | 11.94 | 13.79 | 1.15× |
| Sort | change | shoulder lift | 3.84 | 4.05 | 1.05× |

[Per-joint data](../reports/historical/parent/identical-commands-0019.csv)

## Round 20

Maximum initial arm angle discrepancy was 0.00002°. The latest simulator terminated early in 3 pairs. The smallest fraction of signed latest values inside the measured training range was 96.25%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | shoulder lift | 10.58 | 15.49 | 1.46× |
| Lift | tracking | shoulder lift | 14.59 | 18.69 | 1.28× |
| Lift | change | shoulder lift | 3.38 | 3.77 | 1.12× |
| Stack | bias | shoulder lift | 9.75 | 13.27 | 1.36× |
| Stack | tracking | shoulder lift | 14.27 | 16.28 | 1.14× |
| Stack | change | shoulder lift | 3.96 | 4.74 | 1.20× |
| Sort | bias | shoulder lift | 13.14 | 11.83 | 0.90× |
| Sort | tracking | shoulder lift | 15.64 | 14.89 | 0.95× |
| Sort | change | shoulder lift | 3.94 | 4.19 | 1.06× |

[Per-joint data](../reports/historical/parent/identical-commands-0020.csv)

## Round 21

Maximum initial arm angle discrepancy was 0.00002°. The latest simulator terminated early in 6 pairs. The smallest fraction of signed latest values inside the measured training range was 95.00%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | shoulder lift | 18.62 | 21.10 | 1.13× |
| Lift | tracking | shoulder lift | 19.20 | 22.00 | 1.15× |
| Lift | change | shoulder lift | 3.93 | 4.14 | 1.05× |
| Stack | bias | shoulder lift | 11.57 | 12.96 | 1.12× |
| Stack | tracking | shoulder lift | 14.74 | 16.72 | 1.13× |
| Stack | change | shoulder lift | 4.05 | 4.78 | 1.18× |
| Sort | bias | shoulder lift | 13.93 | 12.08 | 0.87× |
| Sort | tracking | shoulder lift | 16.34 | 15.49 | 0.95× |
| Sort | change | shoulder lift | 3.99 | 4.27 | 1.07× |

[Per-joint data](../reports/historical/parent/identical-commands-0021.csv)

## Round 22

Maximum initial arm angle discrepancy was 0.00001°. The latest simulator terminated early in 3 pairs. The smallest fraction of signed latest values inside the measured training range was 96.25%.

| Task | Metric | Limiting joint | Latest P95 (°) | Training P95 (°) | Margin |
|---|---|---|---:|---:|---:|
| Lift | bias | shoulder lift | 19.16 | 22.23 | 1.16× |
| Lift | tracking | wrist flex | 9.54 | 11.06 | 1.16× |
| Lift | change | shoulder lift | 3.87 | 4.03 | 1.04× |
| Stack | bias | shoulder lift | 12.06 | 12.58 | 1.04× |
| Stack | tracking | shoulder lift | 16.25 | 17.31 | 1.06× |
| Stack | change | shoulder lift | 4.13 | 4.83 | 1.17× |
| Sort | bias | shoulder lift | 17.83 | 14.82 | 0.83× |
| Sort | tracking | shoulder lift | 19.82 | 18.12 | 0.91× |
| Sort | change | shoulder lift | 4.03 | 4.47 | 1.11× |

[Per-joint data](../reports/historical/parent/identical-commands-0022.csv)

Both simulations see identical requested movements. Their contact geometry, dynamics, limits and sensor noise can differ. Open-loop replays measure response to those inputs, not the policy’s success rate. Signed extrema are particularly sensitive to the number of episodes.
