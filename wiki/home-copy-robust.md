# Home Copy with grip recovery

Tower is integrated with the home Luca console from `ca213ba`. It uses the two RGB feeds, joint readings and saved station geometry. The normal Lift and Stack launcher stays unchanged.

## Try it on the home Mac

Use the existing home console installation described in [the setup guide](../arm-ta-interface/README.md). From the repository root with local work saved, run

```sh
git fetch origin codex/home-copy-robustness
git switch --detach FETCH_HEAD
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

The robust home controller checks each addition above the base three times. It checks the planned seat before pickup, the wrist-adjusted position before descent, and the estimated position before opening the jaws. The original controller remains available for comparisons.

For each contact the controller projects the combined center of mass of the upper cubes onto the intersection of the two flat faces. This assumes equal masses, upright 29 mm cubes, and a 0.65 mm edge radius. The default guards require a 4 mm edge margin and at least 55% overlap of the flat area. These are engineering choices for simulation evaluation. The phone remembers hidden blocks, so a disturbance to a lower level can invalidate the estimate. The checks cannot certify dynamic stability.

The wrist fit projects a block aligned with the measured jaw axis into the calibrated image, including lens distortion. It fits its center against the colored outline. The controller samples during transport and requests two fresh frames over the destination. If same-color blocks merge, valid carry samples can replace rejected views. The two most recent valid offsets in the tool frame must agree within 2 mm. The controller limits XY compensation to 3 mm and includes the uncorrected residual when checking support. It preserves the planned height. Missing consensus or more than 6 mm of estimated lateral displacement stops placement. These offsets are camera estimates and can include calibration error. The first cube and preparatory turns on the table retain their existing placement logic.

Loose blocks with outline scores from 0.72 to 0.80 can be refitted with a one-pixel boundary expansion. A recovered outline must exceed 0.80 and agree in center and angle across surveys before use. The home console records rejection reasons, wrist offsets, support margins and overlap under the home_copy event, including the last action on a stop.

### Reproduce offline

Run from the repository root with the project environment. The policy tests use SAPIEN. The wrist regression reads five archived single-block pilot videos. Two stored blue outlines come from different real overhead frames, with a one-pixel erosion applied in the test.

```sh
python -m unittest discover -s tests -p test_tower_feedback.py
python -m scripts.evaluate_home_copy --controller robust --arm pilot --condition station \
  --levels 6 --hz 27 --seed-start 90000 --seeds 5 --contact-stress all \
  --output output/tower-contact.jsonl
```

Add `--supply-photo PATH` for a registered 1280×720 phone image or 640×480 console frame with two separated blocks per color. The detector supplies the initial positions and headings. Later observations come from the simulated cameras. The seeded reference order still varies. For timing tests, add `--timed-cameras`.

Use `none`, `grasp`, `rotation`, `friction` or `all` for paired tests. The simulator perturbs supply position along the pads by up to 3 mm before closure, rotates the released cube by up to 12° after the fingers clear it, and independently scales wood, jaw and table friction by 0.8–1.2. The manipulation perturbations also affect temporary turns. These interventions test sensitivity and do not estimate the forces on hardware. The JSONL records the draws, actual release events, controller log, scored height and stop reason. Use fresh output filenames because the evaluator appends.
