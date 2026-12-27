# Home Copy with grip recovery

Tower is integrated with the home Luca console from `ca213ba`. It uses the two RGB feeds, joint readings and saved station geometry. The normal Lift and Stack launcher stays unchanged.

## Try it on the home Mac

Use the existing home console installation described in [the setup guide](../arm-ta-interface/README.md). From a checkout of main containing the [Tower stability changes](ta-interface/structural-stability.md), run

```sh
uv sync --locked --python 3.12
./"Home Arm TA.command" --luca --home-copy --cameras
./"Home Arm TA.command" --luca --home-copy
```

The first launch checks camera feeds only. The second opens the console. Verify the right arm, saved calibration, clear workspace, wrist view, and all five black phone marks. Use Check readiness before Run. Start with a single cube under supervision, with Stop accessible. Reset moves the arm. Inspect and clear the scene before resetting after a fault. No physical robot has been tested with this version.

With `--luca`, the console offers Lift, Stack and Tower. Adding `--home-copy` preselects Tower. Tower allows 195 seconds. It reads the saved home arm geometry, joint offsets, motion settings, wrist calibration and phone marks. For distant cubes that exceed wrist travel on a straight lift, the planner checks a 10 mm vertical lift followed by an inward path. It requires clearance from both towers and other visible cubes and verifies joint reach on the approach and carry paths.

The initial jaw target ramps from 32% open to 12%, then tightens in small stages only if resistance is insufficient. The hand shifts up to 10.5 mm to compensate for the single moving finger. This is position control. Jaw width and tracking error indicate resistance, without measuring force. The console's existing torque settings are unchanged.

A miss triggers reopening, withdrawal, and a fresh phone scan. The planner avoids the failed grasp angle. A confirmed slip interrupts transport. Unclear views get bounded retries. Invalid encoders, persistent stalls, ambiguous loads and unsafe placements stop the run. A stop can leave a held cube under load. Events are logged under `arm-ta-interface/outputs`.

## Reproduce the stress test

```sh
uv run --locked python -m scripts.evaluate_home_copy --controller robust --arm pilot \
  --condition transfer --calibration-error --hz 26 --elbow-error 2.4 \
  --levels 6 --seed-start 94300 --seeds 8 --output output/home-copy-robust.jsonl
```

For the comparison, select `--controller luca` and a separate output file. Tests use the same task score and 156 s simulated limit. The perturbations include added motor delay, camera and joint calibration errors, image brightness, jaw sensor bias and an elbow target offset. The normal stress test uses synchronous images. Use `--timed-cameras` separately to test camera timing.

On the eight development scenes the revised controller finished 7/8 and the baseline 4/8. Seed 94305 timed out with five levels after extra turns. Two induced misses and two slips in separate two-level tests all recovered. In 12 simulated pickups across seeds 94600–94603, the median maximum sideways displacement during closure went from 10.6 to 2.9 mm versus the earlier abrupt close. Median peak sideways speed sampled at 26 Hz went from 361 to 40 mm/s. These small simulation tests do not establish a hardware success rate.

## Tower feedback and contact tests

See [Structural stability in the Tower task](ta-interface/structural-stability.md) for placement checks, camera feedback, stress-test commands and validation results.
