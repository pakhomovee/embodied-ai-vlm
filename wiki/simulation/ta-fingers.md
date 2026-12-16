# Fingertip collision and compliance experiment

See the [follow-up on cube rotation and fingertip contact](ta-rotation.md) for the localized patch and 240 Hz impact measurements.

**Decision: keep the original contact model.** The new collision surfaces follow the CAD more closely but lose grasps, shift contact timing and reduce robustness. The variants are opt-in for offline simulation. No policy, recorded command, camera, dwell rule or task threshold changed. The 250 nominal cases use the experimental [green placement refit](ta-placement.md) for Sort. Its 80 successes differ from the 78 with original starts.

## Geometry and flex

The original convex hulls bridge recessed pad surfaces. Splitting only at existing vertices can leave unsupported strips. The geometry variant intersects mesh edges with the section planes, shares each intersection ring between neighboring pieces and cooks separate convex shapes. Fixed finger cuts are at local Z −93.5, −83.5, −63.5 and −39 mm. Moving finger cuts are at local Y −71.5, −61.5 and −27 mm.

We sampled the inward surface of the cooked left jaw colliders and the corresponding visual meshes along local X. Each jaw used five lateral tracks spaced at −3, −1, 0, 1 and 3 mm about the pad center, at 0.2 mm depth increments near the tip. Errors are absolute differences where both rays hit. A missing ray intersects the visual mesh only.

| Jaw | Mean error, mm | P90 error, mm | Missing rays | Worst remaining error, mm |
|---|---:|---:|---:|---:|
| Fixed | 1.229 → 0.117 | 2.241 → 0.027 | 1 → 1 of 962 | 5.00 |
| Moving | 1.069 → 0.168 | 1.904 → 0.021 | 20 → 0 of 978 | 11.86 |

The remaining outliers preclude treating these samples as a bound on surface error. The reference is CAD. Pad thickness, wear and loaded deflection on the TA hardware remain unmeasured.

The flex variant splits the 12 g moving assembly into a 10% carrier and a 90% sliding jaw. The passive opening axis has 1 mm travel, an assumed 12 N/mm spring and 22.77 N·s/m damping. Both models retain six commanded joints. The added passive link preserves the original exclusion between neighboring jaw collision shapes. At 30 Hz the median episode peak was 0.100 mm and the maximum was 0.705 mm. Faster transients may be missed. Adding a link also changes constraint solving, so a verdict change cannot be attributed solely to physical softness.

## Demo verification

[Episode verdicts and travel](../../experiments/records/ta-finger-outcomes.csv) record expected baseline outcomes and the combined geometry and flex results. The score uses the first terminal event. Replays continue to the end of the video for image and contact comparisons.

| Task | Baseline | Combined | Lost | Gained |
|---|---:|---:|---|---|
| Lift | 50/50 | 49/50 | 1 | — |
| Stack | 85/100 | 84/100 | 4, 11, 51, 84 | 40, 79, 96 |
| Sort | 80/100 | 74/100 | 5, 6, 7, 28, 77, 84, 87, 94 | 54, 97 |

Of 221 visually likely successes, 195 passed before and 189 after. Of 26 ambiguous clips, 20 and 18 passed respectively. Stack 63, the one labeled failure, still failed. Neither incomplete recording (Stack 19, Sort 29) passed. This small negative set cannot establish a general false-positive rate.

We paired 350 object traces and 5,550 synchronized camera samples. The recorded jaw plateau is a proxy for grip. Count both simulated endpoints within three frames at 30 Hz. Sort green fell from 87 to 69 and red from 87 to 75 per 100 recordings, below the 95% target. Each has 99 usable intervals. Stack red fell from 85 to 64 of 98 usable intervals. All Lift releases were censored.

Mean absolute RGB error at 80×60 improved on Lift wrist (38.00 → 36.10) and Stack wrist (38.95 → 38.29). Sort left wrist worsened (36.34 → 36.62), as did right wrist (41.67 → 41.79). All three front views changed by less than 0.03. At the fixed image checkpoints the left green center median errors in sessions A/B changed from 62.45/66.74 to 66.71/66.53 pixels. Neither met the 10% reduction target. Pickup median/P90 worsened from 42.77/97.03 to 49.16/111.89 px. Mid-transfer median improved from 92.21 to 87.96 px while visibility disagreement rose from 28.28% to 31.31%, beyond the one-point allowance. Center metrics include only jointly visible objects.

## Robustness

The [same grid](ta-robustness.md) replays each Sort recording 13 times on each of two placements. One axis changes at a time. [All counts](../../experiments/records/ta-finger-robustness.csv) cover 2,600 new trials paired with the prior 2,600. Each row gives baseline → combined.

| Starts | Original | Refit |
|---|---:|---:|
| Nominal /100 | 78 → 72 | 80 → 74 |
| ±0.5 mm /400 | 309 → 285 | 308 → 290 |
| ±1 mm /400 | 306 → 289 | 311 → 286 |
| ±2 mm /400 | 306 → 284 | 309 → 283 |
| All shifted /1,200 | 921 → 858 | 928 → 859 |
| Pass all 13 /100 | 67 → 63 | 71 → 63 |

The target is at least 80 fully robust episodes with no nominal losses. Reserved refit shifts fell from 166 to 160 of 240. All 11 overlapping starts in episode 70 still passed after minimal separation. Excluding 29 and 70 gives 916 → 847 of 1,176 shifted refit passes. Of 89 lost shifted refit passes, 55 missed green placement alone, 22 red alone and 12 both. There were 20 gains.

Among the nine formerly sensitive nominal successes, two no longer gripped green. The other seven moved a median 7.50 mm before grip versus 6.69 mm for those same seven previously. The goal is ≤5 mm. Comparing against the earlier nine-case median of 9.85 mm would conceal the missing grips.

The diagnostic refit screen used 7, 21, 23, 28, 43, 64, 68 and 94. The baseline passed 76/104, geometry 69, flex 60 and combined 56. Geometry lost nominal 23, 28 and 94. Flex lost 7, 28 and 64. Combined lost 7, 28 and 94. A 100× stiffer spring with damping scaled accordingly still lost 7, 23 and 28 with baseline geometry and additionally 94 with clipped geometry. This probe changes solver behavior and does not measure real stiffness.

## Where the grasps diverge

- Sort 28 first touches green at frame 284 in both models. By frame 320 the cube has shifted 19.2 versus 16.3 mm. The baseline cube then rolls roughly 90° and enters opposing contact at 335. The candidate stays upright with only moving-finger contact at 335, displaced 21.5 mm. The baseline success itself needs a check against the real cube orientation.
- Sort 94 briefly registers opposing contacts between 195 and 204, then loses the cube. Its underside clears only 0.022 mm. The recorded jaw interval lasts through 235.
- Sort 7 holds green at 241–283 against 239–285 in the recording. The right jaw misses red. In Sort 87 green lifts 46.7 mm but fails the placement requirement.
- Sort 23 improves from 7 to 9 passes across 13 positions. That local improvement does not generalize.

Next, use the two wrist videos to check corner orientation and displacement just before closure, especially 28. Compare against a rigid control with the same link structure and measure physical pad force versus displacement before selecting spring parameters. Recheck both arms, placement dwell, the timing and image limits above, and all 13 positions without changing individual episode starts to recover verdicts.

## Reproduction

Run from the project root with the archived TA data. Use a fresh output directory per build. The audit and grid commands resume completed episodes and support zero-based shards with --workers and --shard.

```sh
uv run --locked --extra lerobot-data python -m scripts.verify_ta_cameras --setup ta_contact --refit-green --output runs/reference/metrics.csv --contacts runs/reference/contacts.csv
uv run --locked --extra lerobot-data python -m scripts.audit_ta_fingers --model both --out runs/fingers
uv run --locked --extra lerobot-data python -m scripts.ta_robustness --out runs/grid
uv run --locked --extra lerobot-data python -m scripts.ta_robustness --out runs/grid --finger-model both
uv run --locked --extra lerobot-data python -m scripts.report_ta_fingers runs/fingers/both runs/reference runs/grid runs/grid/both
uv run --locked --extra lerobot-data python -m scripts.report_ta_robustness runs/grid/both
uv run --locked --extra lerobot-data python -m scripts.view_ta --setup ta_contact --task sort --episode 28 --refit-green --finger-model both
```

For the smaller screen, use --episodes 7 21 23 28 43 64 68 94 with --finger-model geometry or flex. The viewer defaults to baseline.
