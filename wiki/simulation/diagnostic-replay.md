# Camera diagnostics from the December 17 capture and Sort demos

**Updated after receiving the full session.** The checker sheet moved. The [per-frame registration and timing audit](ta-session-audit.md) supersedes the wrist calibration interpretation below. The original renders remain available for comparison.

[Open 48 comparisons](../../runs/diagnostic/index.html) · [Checker render](../../runs/diagnostic/capture.jpg) · [Corner predictions](../../runs/diagnostic/checker.png) · [Pickup sheet](../../runs/diagnostic/pickups.jpg)

The December 17 setup has a different top view. Use its calibration for that capture only. The older Sort demos have a separate candidate calibration. All adjustments are opt-in for offline diagnostics. Default simulation, robot settings, policy inputs and contact parameters are unchanged.

## What survived the scan stop

The original ZIP passed the integrity check. Its SHA-256, measured Sort state, grid dimensions, ten matched right-wrist observations, fit and lens model are in [checker.json](../../experiments/records/camera-diagnostic/checker.json). Keep the original ZIP for the raw images. The two calibration JSON files are identical. The initial checker has 54 corners. The second top frame passes the stationary-board check with 53 visible. The scan stopped at stage zero with a right elbow error of −4.25° and zero scan views saved. The code uses capture.json readings, excluding the target and later scan-stop readings. The additional Lift capture has a right pose but lacks a usable grid. The left Sort image has no visible checker. Its recorded 2.86% opening lies below the simulator's 14.27% lower limit and was clipped to render the arm.

The grid pitch of 21.12 mm follows the recorded 96 mm ruler. This is stronger local scale evidence than the roughly 30 mm cube or assuming the tape forms perfect rectangles. The checker pose uses the existing registration to the right taped area. The archived maximum square discrepancy is 4.86 mm. Submillimetre checker residuals cannot establish absolute workspace accuracy.

| December 17 comparison, 640 × 480 | Sort B prior | Capture fit |
|---|---:|---:|
| Top, median projected corner error on board | 54.81 px | 0.23 px |
| Right wrist, median projected corner error on 10 points | 59.67 px | 3.27 px |
| Right wrist, median with each corner left out in turn | 59.67 px | 5.36 px |
| Right checker, horizontal dark-to-light transition | 18 px | 2 px, same as observed |

The saved top calibration reported 0.30 mm median and 0.57 mm p95 on 14 held-out points from that same image. Its fitted lens height was 607.1 mm compared with 382.3 mm for demo Sort B. The capture also uses the console tangent lens model. The prior column measures the cost of using a different setup. The top pixel check subpixel-refines corners around the saved projection. It is an in-image consistency check. The original maximum grid shift of 106.46 px uses the console's reference projection.

Right-wrist grid IDs are inferred from polarity and the prior model on a partial grid. The regularized fit fixes joint offsets and estimates lens translation, rotation and focal length. The fitted focal length is 1,256.3 px with an assumed centered principal point. The predicted SAPIEN corner residual agrees with the analytical full fit to 0.001 px in median. The left-out p95 is 9.47 px. The same pose underlies every fold. Unknown mechanical offsets, focal length, distortion and absolute grid registration remain coupled. Checker sharpness uses a single measured transition width and does not establish a focus curve. Gripper outlines, cable path, exposure and background remain visibly different.

## Older demo results

[Camera deltas](../../experiments/records/camera-diagnostic/demo.json) · [All measured errors and pair counts](../../experiments/records/camera-diagnostic/summary.json)

Station 8490, Sort only. The static replay sampled 1,188 arm/frame pairs over 100 episodes. Every fifth episode starting at 3 was excluded from the new fits. Those 20 episodes provided 240 paired times per replay mode. This is internal validation since earlier work used the same recordings. Distances below compare the centroids of the largest visible colored patches. They are sensitive to clipping, occlusion and print. Only frames detected in the recording and both renders count. The approach samples are 24, 18, 12 and 8 frames before the recorded jaw plateau. Pickup is two frames after onset. This is a timing proxy at 30 Hz.

| Median localization error in pixels | Pairs | Original | Candidate |
|---|---:|---:|---:|
| Top, reset | 40/40 | 1.84 | 1.35 |
| Top, right approach with physics | 42/80 | 2.81 | 2.10 |
| Top, left approach with physics | 31/80 | 8.85 | 9.19 |
| Right wrist, measured joints and static cube, approach | 63/80 | 25.60 | 11.89 |
| Left wrist, measured joints and static cube, approach | 78/80 | 45.71 | 33.11 |
| Right wrist, physics approach | 63/80 | 21.71 | 20.49 |
| Left wrist, physics approach | 78/80 | 39.73 | 40.96 |
| Right wrist, physics pickup | 20/20 | 24.66 | 48.04 |
| Left wrist, physics pickup | 20/20 | 60.61 | 71.74 |

In the JSON, -1 groups the four approach samples, 2 and 8 are offsets in frames. MAE covers all sampled frames, including detection failures. The left static approach mean channel error increased from 37.77 to 40.90 even though median localization improved. The top full-image error during approach also increased on both sides. Pre-contact accuracy alone would select a poor policy configuration.

The constrained fit uses two session-specific top corrections on archived reset cube rays and a shared correction per wrist over both Sort sessions. Delta order is optical XYZ in mm, local rotation vector in degrees, fractional focal change. Top poses reference the older archive transform. Top focal length is fixed. The wrist objective approximates each visible patch at simulated center depth and uses area as a weak size cue. Occlusion biases it. Both top depth corrections hit the 2 mm bound and the left wrist hits the 4 mm lateral and 5% focal bounds. These are effective corrections with limited identifiability. The starting cubes were themselves estimated using the top recordings.

## Isolating the pickup discrepancy

The viewer holds the original recording fixed and shows four independent renders. The third column changes optical settings only. The fourth sets measured joint positions, including clipped jaw readings, while retaining the same physics cube poses from a separate pass. The last column also estimates the active cube pose from its recorded wrist silhouette using a 30 mm cube and the physics pose as a prior. It optimizes six pose parameters at sparse samples, rejects weak overlaps and falls back to physics when the mask is missing. No recorded pixels enter a simulated frame. A single partially occluded silhouette cannot determine the true pose. The last column uses the answer image and is unsuitable for policy evaluation.

| Episode and frame | Real upper row | Original physics | Camera fit | Measured joints | Fitted cube |
|---|---:|---:|---:|---:|---:|
| 43 right, 76 | 274 | 207 | 201 | 202 | 267 |
| 43 left, 179 | 274 | 183 | 193 | obscured | 271 |
| 68 right, 110 | 390 | 349 | 343 | 369 | 387 |
| 68 left, 245 | 254 | 205 | 211 | 199 | 251 |

The boundary is the upper color pixel at x=320, with a robust local slope over 111 columns. Partial occlusion can switch the measured edge. At 43/76 the fitted cube still has a +6.54° edge slope versus −1.06° recorded. The improvement in the last column shows how much pose can explain. It does not isolate a unique physical cause.

Next use the existing videos to align arm silhouettes and jaw timing across continuous frames, measure whether board displacement varies with arm height, and constrain multi-frame cube trajectories with independent top evidence where visible. The remaining gaps include per-camera timing, true jaw geometry, sensor distortion and focus across depth, contact, friction, slip and policy transfer. No absolute calibration or policy success is established.

## Reproduce

Run from the project root with the archived Sort data, existing walkthrough camera-replay metrics and SAPIEN graphics. The browser comparison uses local files only.

```sh
.venv/bin/python -m scripts.render_checker ~/calibration-20261217.zip
.venv/bin/python -m scripts.diagnostic_replay static --episodes {0..99}
.venv/bin/python -m scripts.fit_diagnostic
fit=runs/diagnostic/demo.json
.venv/bin/python -m scripts.diagnostic_replay static --fit "$fit"
.venv/bin/python -m scripts.diagnostic_replay physics
.venv/bin/python -m scripts.diagnostic_replay physics --fit "$fit"
.venv/bin/python -m scripts.diagnostic_replay measured --episodes 43 68 --fit "$fit"
.venv/bin/python -m scripts.reconstruct_pickups --fit "$fit"
.venv/bin/python -m scripts.diagnostic_replay tracked --episodes 43 68 --fit "$fit"
.venv/bin/python -m scripts.report_diagnostic
```
