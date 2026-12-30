# Run 1 — checking the 2× motor error margin

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

This is the initial design calculation for the older learned motor model. See the [current physical servo checks](DAgger-physical-coverage.md) for realized coverage.

**The moderate condition alone falls short.** Its ±5° constant bias and 0.1° independent noise produce about 4.75° of absolute tracking error and 0.28° of change per tick at the 95th percentile, before physical limits.

## Measurements

I compared 24 saved round-82 rollouts on the learned motors with 200 TA training demonstrations and 24 TA test demonstrations. Sort contributes both arms. The simulator runs cover the full 45 seconds, including unsuccessful recovery attempts.

At 30 Hz, measure `r[t] = measured[t] − sent[t−4]` for each arm joint. Use the 95th percentile of absolute values within each task, then the largest of the three task values for each joint. For bias, use one median residual per arm and episode. For overall tracking and tick-to-tick change, use all valid samples of `r` and `r[t] − r[t−1]`.

Four ticks is a timing reference. Remaining error includes lag mismatch, predictable motion and contacts. The learned model adds no explicit independent noise. These measurements cannot isolate random motor noise.

## Proposed stress condition

The [Run 1 design](DAgger-motor-adaptation.md) assigns this stress condition to 20% of episodes. Evaluate its coverage separately. All angles are in degrees.

| Joint | 2× simulator tracking P95 | Fixed bias range | Correlated error SD | Sampled tracking P95 |
|---|---:|---:|---:|---:|
| Shoulder pan | 2.91 | ±3 | 1.5 | 4.33 |
| Shoulder lift | 6.21 | ±5 | 5 | 11.28 |
| Elbow | 9.14 | ±8 | 5 | 13.04 |
| Wrist flex | 6.24 | ±3 | 3 | 6.76 |
| Wrist roll | 11.27 | ±6 | 5 | 11.88 |

Sample one uniform bias per joint per episode. For this stress condition replace the independent noise in Run 1 with a correlated error. Draw `ε[0] ~ N(0, SD²)`, then use `ε[t] = 0.8 ε[t−1] + 0.6 SD × z[t]` with independent standard normal draws. Preserve the original command limits.

With 200,000 sampled pairs per joint (seed 314), the P95 of absolute bias, combined perturbation and per-tick change each exceeded twice the corresponding simulator and TA training values. The separate TA test comparison missed 2× for elbow bias and wrist flex tracking. The simulator influenced this proposal, so use fresh trials to evaluate it.

**Scope.** This checks perturbations before clipping and physics. Verify realized joint feedback, saturation and task success in a small pilot before adopting the ranges. No training or robot trial was run.

[Per-joint comparison in CSV](DAgger-coverage.csv)
