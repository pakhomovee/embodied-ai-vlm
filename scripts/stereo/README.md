# Trial reconstruction for the Sort left arm

Run from the repository root with the existing occlusion v4 arrays, contour cache and sampled frames in place.

```sh
.venv/bin/python -m scripts.stereo.run
.venv/bin/python -m scripts.stereo.report
.venv/bin/python -m unittest tests.test_stereo tests.test_occlusion
```

Open runs/stereo/index.html alongside the original runs/occlusion directory. Each episode NPZ stores green in meters, quaternion wxyz, grade 0–3 and legacy uncertainty fields. NaN means unavailable. Use these outputs for visual investigation only. The existing benchmark, calibration and physics are unchanged.

Each nearby fresh pair with sufficient area generates six rotation seeds under two view weightings. A 30 mm cube is fitted to rectified support lines and contour samples with an approximate gripper occlusion model. The solver uses the previous track for exposure translation and assumes constant rotation between exposures. It selects a sequence using symmetry-aware rotation and changes in translation corrections. The native projection check can veto a change. Gaps of up to three frames receive interpolated corrections. No attachment to the jaws is imposed.

The support array indexes frame, previous/trial, then overhead/left wrist. It counts the fraction of sampled in-frame outline within 3/12 px of the detected contour. A partial or revised frame is capped at B and below 45% support in either view it is capped at C. These conservative cutoffs are heuristics. Neither agreement nor proximity certifies depth.

Metrics use the existing partial subset from green_front column 6. The 20 reserved episodes have been inspected before. Blind tests remove three adjacent frames every thirteen from all cameras before re-running both stages, including edge extraction. They score only masked times with measurable silhouettes. The score is a per-frame mean absolute error across projected support directions with one-sided treatment at the image boundary. Fingers can hide true extremes. Metrics are image-space proxies. Arrays give count, median, P90 and maximum. The bootstrap summarizes paired episode median changes.

For the two visual spot checks, approximate exposed top contours were traced in native pixels. Sort 8 frame 252 used (326,124), (343,145), (371,127). Sort 53 frame 205 used (519,174), (498,183), (466,215), (483,235), (513,222). Sample each consecutive segment at 21 equally spaced points including endpoints and take absolute pointPolygonTest distances to the unrounded convex hull from projection. These illustrative traces were never solver inputs. Neither example is independent validation.

The largest unresolved issue is the lower edge in Sort 53. Next compare against independently labeled finger masks and track printed face features over time. Check the same features across several stationary poses for systematic calibration bias before attributing moving-frame residuals to timing or slip.
