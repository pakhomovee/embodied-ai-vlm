# Sort robustness to small green cube shifts

See the [fingertip geometry and compliance study](ta-fingers.md) for the full replay comparison and the decision to retain the baseline.

Keep the [green pose refit](ta-placement.md) experimental. It improved the number of episodes that pass the entire test grid from 67 to 71. It also lost more previously successful grasps at 0.5 mm. The small aggregate difference does not establish a general advantage.

## Test design

For all 100 recorded Sort trajectories, we replayed both the original and refitted green cube pose under `ta_contact`. Each grid has a nominal center and four translations per distance (±X, ±Y separately). Positive X is away from the arm bases, positive Y to the left. The red start, both yaws, motion inputs, optics, task scorer and reset seed are fixed. No policy was run or changed. This measures sensitivity of recorded actions to placement errors. A live visual policy could respond differently to a shifted object.

We checked the first terminal event at 240 Hz and sampled grip diagnostics at the 30 Hz control rate, stopping at the first event or clip end. A recorded grip requires opposing loaded contacts on the left jaw pair. Clearance is the height of the cube underside. The 5 mm diagnostic never enters task scoring. A contact lasting less than one sample can be missed. The archive includes incomplete Sort 29. Shifts are not clamped to the middle zone.

## Paired results

[Summary](../../experiments/records/ta-sort-robustness-summary.csv) and [episode results](../../experiments/records/ta-sort-robustness.csv). Counts refer to simulated Sort successes. All 200 nominal outcomes reproduced the frozen records.

| Distance | Original | Refit | Pass every direction, original / refit | Lost nominal passes, original / refit |
|---|---:|---:|---:|---:|
| Nominal | 78/100 | 80/100 | — | — |
| 0.5 mm | 309/400 | 308/400 | 75 / 74 | 6 / 12 |
| 1 mm | 306/400 | 311/400 | 73 / 75 | 8 / 9 |
| 2 mm | 306/400 | 309/400 | 70 / 73 | 11 / 11 |
| All shifted starts | 921/1200 | 928/1200 | 67 / 71 including nominal | 25 / 32 |

The original profile recovered 15 shifted passes from episodes that failed at nominal. The refit recovered none. Of 80 refit nominal successes, 71 survived every shift. The other nine lost 32 of 108 shifted trials. Sixteen losses lacked opposing contact and sixteen never cleared 5 mm. Four episodes account for 26 of these 32 losses. The remaining five were 1, 7, 24, 42 and 84. Across all refit trials including nominal failures, there were also misses attributable to the red placement, zone boundaries or dwell. Always separate these from a lost green grasp.

The refit improved the shifted pass fraction by 0.58 percentage points. A paired bootstrap resampling whole episodes 10,000 times gives a descriptive 95% interval of −0.17 to +1.42 points. The reserved 20 episodes scored 164/240 and 166/240. These episodes were previously inspected during calibration.

## Mechanisms

The nine sensitive nominal successes had a median 15 frames from first sampled finger contact to grip, compared with 3 for the 71 stable successes. The corresponding median horizontal displacement of the cube center by first grip was 9.85 vs 3.92 mm. These are associations. Earlier touches can include other attempts.

| Refit episode | Shifted passes | What changed |
|---|---:|---|
| 23 | 6/12 | Moving 0.5 mm toward the base removed a grazing fixed-finger contact at frame 177. First touch moved to 220. The resulting trajectory missed the opposing grip. |
| 28 | 4/12 | A 0.5 mm shift toward the base left first touch at 284 but produced 22.3 mm of separation between simulated cube centers by frame 335. The shifted jaw missed. |
| 64 | 7/12 | With 0.5 mm leftward displacement both runs gripped at frame 236. Peak underside clearance fell from 65.65 mm to 0.03 mm. The shifted grasp failed during lift. |
| 94 | 5/12 | Six low lifts and one missed grip. |
| 43 and 68 | 12/12 each | Stable controls. In 68, 0.5 mm leftward displacement changed peak clearance by less than 0.5 mm. |

The initial red and green footprints overlapped in 11 cases, all in Sort 70. This includes the nominal refit by about 0.04 mm. We separately reran each after translating green along the shortest separating axis with 0.001 mm numerical clearance. All 11 still passed. Excluding episodes 29 and 70 gives 909/1176 vs 916/1176 shifted successes.

## Testing simulator changes

Each probe used the same eight diagnostic episodes (7, 21, 23, 28, 43, 64, 68, 94), 13 positions each around the refit. This is a targeted screen. The four alternatives all lost at least one nominal success.

| Variant | Passes / 104 | Lost nominal episodes |
|---|---:|---|
| Retained | 76 | None |
| 1 mm predictive margin on green and left jaws, unchanged rest gap | 72 | 23, 28 |
| Four velocity solver iterations on green and left articulation | 70 | 28, 64, 94 |
| Jaw torsional patch radius 3 mm, minimum 1 mm | 75 | 7 |
| 480 Hz with unchanged command rate and dwell duration | 71 | 7, 23, 94 |

The higher-rate probe changed 25 individual outcomes. This shows numerical sensitivity in addition to geometric sensitivity. A reduced prediction margin also changes when the solver considers contacts. It does not change finger size. None of these probes was applied to the default simulator.

Next, measure the approach just before the first graze and the displacement through closure using both wrist and top video. Use the observations to constrain pad shape and compliance before fitting friction. Compare contact order, corner rotation, grip timing and slip on held-out clips. Require improved all-direction success without losing nominal successes or introducing false positives. Do not select an offset per episode based on its verdict.

## Reproduce

From the repository root with the archived Sort joint data and SAPIEN available, run

```sh
uv run --locked --extra lerobot-data python -m scripts.ta_robustness
uv run --locked --extra lerobot-data python -m scripts.report_ta_robustness runs/ta-robustness
uv run --locked --extra lerobot-data python -m scripts.ta_robustness --separate
uv run --locked --extra lerobot-data python -m scripts.ta_robustness --probe half-step --episodes 23 64 28 68 43 7 94 21
```

The runner resumes completed episode files. Choose a fresh `--out` for a new build. To distribute work, launch separate processes with the same `--workers N` and distinct `--shard` values from 0 to N−1. The other probes are `margin`, `iterations` and `torsion`. The report expects the paired original and refit grids. Probe and separation reruns are in their own subdirectories.
