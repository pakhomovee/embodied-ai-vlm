# Sort seed 3 localization

## Setup

Replay Sort seed 3 with the default calibration, automatic grasp selection, and both color assignments. Use the front camera for the initial pose and the wrist camera for grasp confirmation. On macOS the runner uses Chrome's SwiftShader renderer through the same shim as the Lift and Stack terminal evaluation.

Run from the repository root.

```sh
uv run --locked --project final python final/evaluate_sort_localization.py
```

The runner prints the full paths to the screenshots and per-trial logs. It covers both Sort seed 3 mappings, plus Lift seed 2 and Stack seed 75.

## Results

The cube assigned to the right arm is visible as a narrow diamond. The 3×3 morphological opening shortened its silhouette at the tips. The pose fit measured 1.65 px RMS error against a 1.60 px limit. Retrying with morphological closing alone preserved the tips and reduced the error to 0.85 px under the same acceptance criterion.

Both color assignments recovered the affected cube at XY (0.2985, 0.3134) m, 0.12 mm from the simulator's initial center. The wrist camera confirmed the cube in both trials. The detector used camera images and calibration. The simulator center was used to measure the error.

Both Sort runs passed with 381 stable ticks each (120 required). On the first right-arm attempt, the other cube blocked feasible staging. The working-tree policy cleared the right arm, sorted with the left arm, then retried successfully with the right. Lift seed 2 and Stack seed 75 also passed. [Run logs](/var/folders/4q/n0_fq7p9423fl72mrq4yt_tr0000gn/T/sort-localization-oti7ana3)

- [Raw front camera](evaluation/sort_seed3/front_before.png)
- [Localized cubes, red right](evaluation/sort_seed3/red_right_localized.png)
- [Localized cubes, green right](evaluation/sort_seed3/green_right_localized.png)
- [Final positions, red right](evaluation/sort_seed3/red_right_after_policy.png)
- [Final positions, green right](evaluation/sort_seed3/green_right_after_policy.png)
