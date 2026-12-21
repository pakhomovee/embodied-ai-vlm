# Rigid wrist mount calibration

[Comparison viewer](../../runs/mount-fit/index.html) · [Results and parameters](../../experiments/records/mount-fit.json)

**Decision — retain Phase 3b as default.** The opt-in `--mount-fit` profile models a lens that stays centered on the board normal. All tasks use the same right mount. The automatic tests verify that the rendered optical origins and axes agree with the physical model and that the arm offsets and travel remain unchanged.

## Measurements and assumptions

- I seeded the long carrier edge and lens rim by hand on all five original JPEGs, refined the lines with local image gradients, and used the CAD carrier span of 35 mm as scale. The projected barrel estimates range from 18.65 to 22.57 mm. Combining the nearly duplicate left views before taking the median gives 20.40 mm. This is a perspective-dependent prior. There was no calibrated phone lens or full multiview CAD reconstruction. The nominal 25° carrier comes from CAD.
- The fit assumes a centered lens, common pupil distance, a shared 6D mount near the CAD pose and bounded side corrections. I initialized pupil depth 2.1 mm behind the estimated rim. The selected candidate reaches its forward bound at 20.13 mm from the PCB. The opposing per-side corrections were limited to 1 mm and 1° per component relative to the shared fit. The physical optical center remains uncertain.
- I registered the moving sheet separately in each usable TA capture. Five representatives from 13 right-wrist pairs constrain the lens and contribute corner residuals. The model weights within-frame geometry more heavily than absolute alignment due to uncertainty in the TA arm and table transforms. Fitting the right lens with independent camera poses gives 1,201.33 px focal length, k1 −0.49958 and 1.08 px RMS. The left has no usable checker. It shares k1 and reached its −2% focal bound at 1,177.30 px. The principal point is assumed centered.
- With TA joint readings, the existing TA arm model and one rigid mount, median corner errors by representative capture changed from 60.4, 63.2, 69.3, 52.4 and 54.3 px to 54.0, 57.2, 68.4, 49.7 and 51.6 px. These are calibration observations. The residual includes sheet alignment, hand–eye calibration, joint and base errors. A low independent-pose RMS does not establish a correct hand–eye transform.
- I used original demonstration pre-closure contours, finger annotations and overhead PCB observations. Cube and PCB tracks use development episodes for fitting, modulo-five remainder 1 for model selection and remainder 3 for evaluation. Existing finger annotations are reused fit diagnostics. Earlier phases have seen reserved episodes. The best of eight constrained options scored 56.65 against 55.26 for Phase 3b on the validation objective (lower is better). I retained the best constrained option for comparison.

## Recorded image comparisons

Paired center errors at native 640 × 480, median / P90 in pixels. The intervals use 2,000 whole-episode bootstrap resamples of the change in median, seed 42. The paired counts require valid real and simulated detections. The independent camera selector includes failed detections.

| Wrist | Pairs | Phase 3b | Rigid | 95% change interval |
|---|---:|---:|---:|---:|
| Lift right | 40/40 | 13.00 / 25.12 | 13.65 / 25.80 | −1.51 to +2.68 |
| Stack right | 80/80 | 8.73 / 20.67 | 8.76 / 24.18 | −1.12 to +1.70 |
| Sort right | 63/80 | 11.99 / 21.27 | 12.48 / 25.75 | −2.08 to +2.50 |
| Sort left | 78/80 | 31.42 / 89.01 | 29.32 / 85.08 | −7.32 to +1.76 |

Earlier Sort left median improved from 39.92 to 38.55 px, later from 25.73 to 21.70 px. The overall worst case rose from 275.24 to 288.84 px. These replays set measured joints at the original camera times and hold cubes at their initial poses. Pre-grasp displacement can invalidate the comparison. The examples also show differences in markings, shadows and visibility.

Reserved left outline median rose from 20.51 to 21.68 px even though the fitted fingertip median fell from 2.49 to 1.36 px. With the wrist entirely withheld during trajectory reconstruction, Sort left median silhouette error rose from 43.99 to 45.78 px on 1,566 samples. Sort right fell from 16.87 to 15.58 px on 3,912 samples. Neither meets the 25 / 12 px gates. These controls use the same jaw censoring and temporal prior on both sides. The highest priority is resolving the TA board-to-arm registration with independent overhead robot landmarks, then distinguishing displaced cubes from camera errors. No physics or policy defaults changed.

## Reproduction

The ignored runs/mount-fit/source folder contains local copies of the five photos and TA ZIP. Existing Phase 3b observations and Phase 4a tick caches are required. The reconstruction command resumes from runs/paired-arm/recon-mount by episode filename. Use a fresh cache when changing parameters.

```sh
.venv/bin/python -m scripts.mount_fit.evidence
.venv/bin/python -m scripts.mount_fit.fit
.venv/bin/python -m scripts.mount_fit.render
.venv/bin/python -m scripts.paired_arm.reconstruct --mount-fit
.venv/bin/python -m scripts.mount_fit.report
.venv/bin/python -m scripts.view_ta --setup station_8490 --task sort --episode 18 --mount-fit
```
