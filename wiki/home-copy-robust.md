# Home Copy with grip recovery

This opt-in controller builds on Luca's `4f22bfe` and the calibrated home simulator. It uses the two RGB feeds, joint readings and saved station geometry. The normal Lift and Stack launcher stays unchanged.

## Try it on the home Mac

Use the existing home console installation described in [the setup guide](../arm-ta-interface/README.md). From the repository root, with local work saved and the bundle downloaded, run

```sh
git fetch origin main
git fetch ~/Downloads/home-copy-robustness.bundle refs/heads/codex/home-copy-robustness
git switch -c codex/home-copy-robustness FETCH_HEAD
uv sync --locked --python 3.12
./"Home Arm TA.command" --home-copy --cameras
./"Home Arm TA.command" --home-copy
```

The first launch checks camera feeds only. The second opens the console. Verify the right arm, saved calibration, clear workspace, wrist view, and all five black phone marks. Use Check readiness before Run. Start with a single cube under supervision, with Stop accessible. Reset moves the arm. Inspect and clear the scene before resetting after a fault. No physical robot has been tested with this version.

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
