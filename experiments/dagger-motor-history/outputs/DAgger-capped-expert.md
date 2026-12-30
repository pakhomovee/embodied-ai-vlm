# Historical DAgger results with MT-06 B offsets and BinaryGripper

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

These scores use the earlier evaluation settings. See [current training and scores](DAgger-canonical.md) for the canonical run.

Every round uses the same 11 starts in the latest simulator at `256cc90` with physical servos, station 8490, fitted wrist cameras and the `ta-rgb-v1` profile. Lift gets 10 seconds, Stack 13 and Sort 45. All scores use actor 0 alone with external correction off. Round 9 uses the previous evaluation of these same weights with the student rate limit removed. With that limit, the same weights scored 7/11 (Lift 5/5, Stack 2/3, Sort 0/3). The simulator retains absolute joint limits, servo physics and gripper control.

| Round | Lift | Stack | Sort | Total | Fresh windows | Replay draws | Updates this round |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9 | 5/5 | 1/3 | 0/3 | **6/11** | 0 | 0 | 0 |
| 10 | 4/5 | 1/3 | 0/3 | **5/11** | 12,000 | 57,024 | 1,266 |
| 11 | 5/5 | 1/3 | 0/3 | **6/11** | 12,000 | 59,968 | 1,312 |
| 12 | 5/5 | 1/3 | 2/3 | **8/11** | 12,000 | 62,976 | 1,359 |
| 13 | 4/5 | 2/3 | 0/3 | **6/11** | 12,000 | 65,984 | 1,406 |

Round 10 reuses the 12,000 decisions from the frozen round 9 actor with fresh labels from the original rate-limited expert. Later rounds collect 12,000 new decisions each. The first pass covers every decision. A second pass samples 12,000 with priority for failures, recovery and high error. Replay uses the parent’s rounds 1–9 and completed rounds of this branch. Their original labels are preserved. Training aligns labels by delay, subtracts the sampled motor bias and projects onto absolute joint bounds. There is no penalty for changes in commanded angle. The small repeated test is a progress indicator. It cannot establish transfer to hardware.

[Training specification](../spec.md) · [Archived comparison](DAgger-uncapped.md) · Per-episode results · Training reports · Logs

[Measured motor coverage](DAgger-capped-expert-coverage.md)
