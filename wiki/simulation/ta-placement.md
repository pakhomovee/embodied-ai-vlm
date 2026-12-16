# Sort placement and grip sensitivity

The experimental `--refit-green` option changes only the initial green cube center in recorded Sort replays with `ta_contact`. It leaves both cameras, the red cube, cube yaw, mass, contact model, jaw requests, joint trajectories and scoring fixed. Seeded simulation, policy evaluation and hardware remain unchanged.

See the [paired perturbation study](ta-robustness.md) for all 100 Sort episodes with shifts of ±0.5, ±1 and ±2 mm.

## Reproduce

Use the TA LeRobot archive and SAPIEN setup described in [the replay guide](ta-refined.md). The first command requires the videos and writes a new estimate for comparison with the saved centers. Playback uses the saved centers.

```sh
uv run --locked --extra lerobot-data python -m scripts.fit_ta_green
uv run --locked --extra lerobot-data python -m scripts.view_ta --setup ta_contact --refit-green --task sort --episode 23
uv run --locked --extra lerobot-data python -m scripts.replay_ta_fixed --setup ta_contact --refit-green --archive
uv run --locked --extra lerobot-data python -m scripts.verify_ta_cameras --setup ta_contact --refit-green --output runs/placement.csv --contacts runs/placement-contacts.csv
```

[Front-view estimates](../../experiments/records/ta-green-centers.csv) use the median of frames 1, 3, 5, 7 and 9 at 640 × 480. The fit uses the calibrated front pose for the recording session and the projected outline of a 30 mm cube, including the sides. The [estimator](../../scripts/fit_ta_green.py) reads no action data or outcomes. The replay uses the original center plus 75% of the difference from the new estimate. The same weight applies to all 100 recordings. [Saved simulator outcomes](../../experiments/records/ta-green-outcomes.csv) are used only for regression checks.

The two center estimates disagree by a median 0.74 mm and a 90th percentile of 1.01 mm for green. The 75% weight was selected after screening these recordings. Both estimates depend on the same camera calibration. The disagreement measures sensitivity, not physical accuracy. Do not treat the reserved split as independent confirmation.

## Where the trajectories diverge

The following frame numbers are zero-based, sampled at 30 Hz from a 240 Hz simulation. Contact means a load on a jaw. Grip requires opposing contacts. The recorded interval is an encoder proxy from the [visual audit](ta-evidence.md).

| Sort episode | Original grip | Refit grip | Recorded jaw interval | Simulated peak underside clearance |
|---|---|---|---|---:|
| 23 | None | 230–275 | 232–276 | 0.02 → 81.14 mm |
| 64 | 236–242, then brief retries | 236–275 | 237–277 | 7.80 → 65.65 mm |
| 28 | 334–403 | 335–403 | 335–404 | 92.03 → 86.04 mm |
| 68 | 242–284 | 242–284 | 243–285 | 73.69 → 72.72 mm |

**Sort 23.** The fixed finger contacts the upper edge at frame 221. The cube tips and its center shifts about 6.7 mm horizontally by 232 while the underside remains on the table. At 232 a reference point near the pinch center in the simulated gripper is about 21 mm higher than the same point calculated from recorded encoders using the same URDF. This discrepancy developed during contact. It is not a measured physical camera offset. Shifting the start by about +0.75 mm forward and +0.13 mm left recovers the transfer. The red cube's final tape clearance remains ambiguous in video.

**Sort 64.** The fixed finger briefly contacts the table at 232. The green cube is off-center across the finger width. Opposing contacts register at 236 and break by 243. The jaw closes further as the cube slips free. The same gripper reference point is only about 1.3 mm low at 237. With the new initial position (+0.50 mm forward, −0.43 mm left), the cube stays in the grip through frame 275. The recording shows a successful transfer.

The overhead camera cannot establish the exact cube pose under the approaching arm. A supplementary scan could fit the unobstructed green outline in only 11 episodes 20 frames before jaw closure. Neither example proves the original starting position was wrong.

## Controlled comparisons

All rows used 100 Sort replays. The timing column counts green grips with both endpoints within three frames of the recorded interval. Missing intervals stay in the denominator.

| Change from ta_contact | Task passes | Timing matches | Earlier passes lost |
|---|---:|---:|---:|
| Original | 78 | 85 | 0 |
| More convex sections on left fingers | 72 | 81 | 6 |
| Left arm stiffness 160 and damping 9 | 76 | 86 | 2 |
| Left jaw static/dynamic friction 1.3/1.2 | 77 | 85 | 1 |
| Left jaw static/dynamic friction 0.8/0.7 | 76 | 84 | 2 |
| Refit green yaw only | 77 | 84 | 2 |
| Refit green center and yaw | 77 | 84 | 2 |
| Full center adjustment | 78 | 85 | 2 |
| Half center adjustment | 78 | 84 | 1 |
| Only shifts above one nominal sensor pixel | 79 | 86 | 1 |
| Three-quarter center adjustment | 80 | 87 | 0 |

## Verification and decision

We reran 250 demonstrations with 5,550 synchronized image pairs. Lift stayed at 50/50 and Stack at 85/100. Only Sort 23 and 64 changed verdict. Among 74 visually likely Sort successes, agreement improved from 60 to 61. The other gain is in the ambiguous group. The incomplete Sort clip remains a miss. Median left jaw error fell from 0.449 to 0.440 percentage points. The existing camera and timing targets remain unmet.

| Green center in left wrist | Median error in pixels | 90th percentile in pixels |
|---|---:|---:|
| Session A | 62.14 → 62.45 | 165.21 → 164.59 |
| Session B | 65.61 → 66.74 | 182.61 → 182.08 |
| Pickup | 46.00 → 42.77 | 102.40 → 97.03 |
| Transfer | 88.37 → 92.21 | 166.29 → 165.71 |
| Reserved episodes | 73.52 → 67.37 | 196.49 → 184.87 |

Overall visibility mismatch fell from 10.17% to 9.75%. Mean image error at 80 × 60 changed from 22.40 to 22.39 for the top, 36.44 to 36.34 for the left wrist and 41.76 to 41.67 for the right. Small average changes mask large changes in individual grasps. Keep the candidate opt-in. The next check should measure robustness to independent pose uncertainty around each estimate and compare against new recordings before selecting a default.
