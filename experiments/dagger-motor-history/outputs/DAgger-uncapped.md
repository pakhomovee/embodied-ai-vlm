# DAgger resumed from round 9

> Historical note. The [final specification](../spec.md) and [canonical results](DAgger-canonical.md) supersede earlier settings and scores.

Every round uses the same 11 starts in the latest simulator at `256cc90` with physical servos, station 8490, fitted wrist cameras and the `ta-rgb-v1` profile. Lift gets 10 seconds, Stack 13 and Sort 45. All scores use actor 0 alone with external correction off. Round 9 is evaluated again with the arm command change limit removed. With that limit, the same weights scored 7/11 (Lift 5/5, Stack 2/3, Sort 0/3). The simulator retains absolute joint limits, servo physics and gripper control.

| Round | Lift | Stack | Sort | Total | Fresh windows | Replay draws | Updates this round |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9 | 5/5 | 1/3 | 0/3 | **6/11** | 0 | 0 | 0 |
| 10 | 5/5 | 0/3 | 0/3 | **5/11** | 12,000 | 57,024 | 1,266 |

Each round uses 12,000 distinct new decisions. The first pass covers every decision. A second pass samples 12,000 with priority for failures, recovery and high error. Replay uses the parent’s rounds 1–9 and completed rounds of this branch. Their original labels are preserved. Training aligns labels by delay, subtracts the sampled motor bias and projects onto absolute joint bounds. There is no penalty for changes in commanded angle. The small repeated test is a progress indicator. It cannot establish transfer to hardware.

Per-episode results · Training reports · Logs

[Measured motor coverage](DAgger-uncapped-coverage.md)
