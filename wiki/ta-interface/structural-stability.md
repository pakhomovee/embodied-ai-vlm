# Structural stability in the Tower task

The [home TA interface](../../arm-ta-interface/README.md) runs Luca’s Tower task through Stanley’s [robust controller](../../src/so101/policy/scripted/home_robust.py). Commit `cd0b4a6` adds support checks, wrist feedback and a second opportunity to detect faint loose cubes. Lift and Stack keep their existing behavior.

**Validation status** — The changes have been tested in simulation and against archived camera recordings. They still need a supervised physical Tower trial.

## Why the controller changed

During the physical run, the overhead camera reported offsets of 4.3, 8.9 and 12.9 mm from the remembered base at levels two through four. After the fifth placement the controller could no longer confirm the supporting tower. The missing synchronized footage leaves the exact sequence of events uncertain.

The previous “placement stable” message described joint settling. A gripper can settle while the cube sits off-center between its fingers. In five reconstructed stacks, moving the fifth cube another 2 mm outward caused four to lose the top cube in a three-second gravity test. That sensitivity motivated two separate checks of the intended support and the position of the held cube.

## How placement decisions work

The robust home controller checks each addition above the base three times. It checks the planned seat before pickup, the wrist-adjusted position before descent, and the estimated position before opening the jaws. The original controller remains available for comparisons.

For each contact the [support calculation](../../src/so101/policy/scripted/home_support.py) projects the combined center of mass of the upper cubes onto the intersection of the two flat faces. This assumes equal masses, upright 29 mm cubes, and a 0.65 mm edge radius. The default guards require a 4 mm edge margin and at least 55% overlap of the flat area. These are engineering choices for simulation evaluation. The phone remembers hidden blocks, so a disturbance to a lower level can invalidate the estimate. The checks cannot certify dynamic stability.

## Camera feedback and diagnostics

The [wrist fit](../../src/so101/policy/scripted/home_station.py) rejects deeply indented outlines that can result when two same-color cubes merge in the image. It projects a block aligned with the measured jaw axis into the calibrated image, including lens distortion. It fits its center against the colored outline. The controller samples during transport and requests two fresh frames over the destination. If same-color blocks merge, valid carry samples can replace rejected views. The two most recent valid offsets in the tool frame must agree within 2 mm. The controller limits XY compensation to 3 mm and includes the uncorrected residual when checking support. It preserves the planned height. Missing consensus or more than 6 mm of estimated lateral displacement stops placement. These offsets are camera estimates and can include calibration error. The first cube and preparatory turns on the table retain their existing placement logic.

Loose blocks with outline scores from 0.72 to 0.80 can be refitted with a one-pixel boundary expansion. A recovered outline must exceed 0.80 and agree in center and angle across surveys before use. The home console records rejection reasons, wrist offsets, support margins and overlap under the home_copy event, including the last action on a stop.

## Reproduce offline

Run from the repository root with the project environment. The policy tests use SAPIEN. The wrist regression reads five archived single-block pilot videos. Two stored blue outlines come from different real overhead frames, with a one-pixel erosion applied in the test.

```sh
python -m unittest discover -s tests -p test_tower_feedback.py
python -m scripts.evaluate_home_copy --controller robust --arm pilot --condition station \
  --levels 6 --hz 27 --seed-start 90000 --seeds 5 --contact-stress all \
  --output output/tower-contact.jsonl
```

Add `--supply-photo PATH` for a registered 1280×720 phone image or 640×480 console frame with two separated blocks per color. The detector supplies the initial positions and headings. Later observations come from the simulated cameras. The seeded reference order still varies. For timing tests, add `--timed-cameras`.

Use `none`, `grasp`, `rotation`, `friction` or `all` for paired tests. The simulator perturbs supply position along the pads by up to 3 mm before closure, rotates the released cube by up to 12° after the fingers clear it, and independently scales wood, jaw and table friction by 0.8–1.2. The manipulation perturbations also affect temporary turns. These interventions test sensitivity and do not estimate the forces on hardware. The JSONL records the draws, actual release events, controller log, scored height and stop reason. Use fresh output filenames because the evaluator appends.

## Results and limitations

The automated checks passed across 29 policy and simulator tests and six mocked console tests. The [feedback regressions](../../tests/test_tower_feedback.py) include a leaning tower where each adjacent pair passes individually, a merged yellow outline and five archived wrist recordings. Those recordings establish that the fitter can extract positions from real images. They lack independent measurements of cube centers.

Fifteen six-level simulations used seeds 90000–90004 and the same blue, blue, red, yellow, yellow, red order as the physical run. The reconstructed group used one photo-derived layout and four small variations. The transfer group added camera, calibration and actuator disturbances. Distances below use simulated cube centers near completion.

| Scene | Six levels completed | Median top-to-base distance | Largest adjacent offset |
|---|---:|---:|---:|
| Standard station, 30 Hz | 5/5 | 2.35 mm | 3.18 mm |
| Reconstructed layout, 27 Hz | 5/5 | 2.22 mm | 3.93 mm |
| Reconstructed layout with transfer errors, 27 Hz | 5/5 | 2.01 mm | 7.85 mm |

Before the changes, the same reconstructed 27 Hz cases also finished 5/5, with a median top-to-base distance of 3.84 mm. These small, related samples show a change in alignment. They cannot establish a hardware success rate.

### Remaining failure under release rotation

A separate [contact stress test](../../scripts/home_copy_stress.py) used the real photo for supply positions and varied the reference order by seed. The command above with `--supply-photo` runs this type of test. The original between-run photo is local. Results will vary with a different photo.

With all disturbances active, two of five runs finished. Seeds 90001, 90002 and 90004 reached five levels before the 156-second simulation deadline. Retesting two of those seeds isolated the effect of rotation.

| Disturbance | Seed 90001 | Seed 90002 |
|---|---|---|
| None | Completed, 3 turns | Completed, 3 turns |
| Grasp displacement only | Completed, 3 turns | Completed, 3 turns |
| Friction only | Completed, 3 turns | Completed, 3 turns |
| Release rotation only | Timeout, 5 turns | Timeout, 4 turns |

When the released orientation falls outside the tilted pickup window, the controller spends time turning the cube again. The tests retained the original deadline and stop conditions. The next physical validation should record synchronized wrist and overhead views so the team can distinguish a poor grasp, a shift during release and movement during withdrawal.
