# How reliable are the TA joint offsets?

**The geometry supports a negative right elbow adjustment in the replay model. Its exact magnitude depends strongly on the wrist camera assumptions.** Keep the original value for reproducing the simulator. No angle here is a verified correction for physical commands.

[All estimates and sensitivity tables](estimates.md) · [Original experiment](../experiments/ta-replay-alignment.md) · [Original profile](../configs/setup/ta_fixed.yaml)

## What the camera evidence establishes

The [TA reference package](../guidance/track1_details/track1_reference_scripts/README.md) supplies five checkerboard images, example calibration and distortion scripts, a robot model and example camera placements. Its [front lens model](../guidance/track1_details/track1_reference_scripts/scripts/undistort.py) gives focal lengths of 570.22 and 570.18 px, principal point (327.46, 260.84) px and five distortion coefficients at 640 × 480. The simulator carries those values in [track1.yaml](../configs/setup/track1.yaml). The example renderer also illustrates a wide field of view. These examples alone cannot tell us where the lens sat in each recording.

* **Overhead camera.** The [video study](../wiki/simulation/ta-front-comparison.md) held the lens parameters and tape geometry fixed and fitted a virtual camera position and orientation to four tape crossings. It recovered usable crossings in 249 of 250 reset frames. The Lift fit reduced held-out intersection error from 34.7 to 2.2 px and transferred to Stack at 2.1 px. Sort shifted about 27 px between episodes 48 and 49. Separate fits gave 2.3 and 2.2 px. The outer rail still missed by 3.5–6.5 px. A framing change can also come from cropping or tape movement. The fitted view converts cube silhouettes into initial table positions used by every refit here.
* **Wrist cameras.** The [TA example](../guidance/track1_details/track1_reference_scripts/scripts/robot.py) attaches a camera to the model's camera link with a 50° vertical field of view. The [first fit](../wiki/simulation/ta-calibration.md) rotated the mount, adjusted each camera's aim and fitted jaw travel and blur using fingertip landmarks. It reproduced nearby right fingertips within about 7–8 px on held-out Lift and Stack images. More distant cubes still projected poorly.
* **Additional video measurements.** The [later fit](../experiments/ta-replay-alignment.md) combined pre-grasp wrist silhouettes, finger corners, synchronized joint states and estimated cube positions. It fitted a timing shift, orientation and focal length along with arm and base geometry. Assuming a center at (2, 66.3, −8) mm in gripper coordinates gave effective focal lengths of 1,206 px right and 1,139 px left. Those values depend on the assumed center. The [later session refinements](../wiki/simulation/ta-refined.md) also estimated color response, distance-dependent blur and session-specific geometry. This study tests the earlier shared offsets before those refinements. No new video annotation or camera capture was needed.
* **Home cameras.** The [iPhone and home wrist fits](../wiki/home_arm_params.md) used the home board, tape and photographs. No home optics or angular corrections enter these results.

## How to read the experiments

Offsets add to the follower's midpoint-relative degrees in simulator forward kinematics. Each fit minimizes a robust loss on closure geometry, wrist cube outlines and, where specified, fingertip corners. It retains the original regularization, jaw geometry, overhead views, assumed 30 mm cube, 7.1 mm lateral pinch point and 3 mm fingertip clearance target. These assumptions can bias every resample in the same direction.

1. **Episode bootstrap.** Resample 116 right training episodes within Lift and Sort and 73 left episodes within the two Sort sessions. Repeat 500 times per arm under each of two camera models, using matched resamples. All frames from an episode travel together. The original fingertip calibration labels remain fixed. The camera aim, focal length, timing, base and joint offsets can move. Only the second model can also move the wrist camera center. The 2.5th and 97.5th percentiles describe sampling variation conditional on those choices. They do not measure physical accuracy.
2. **Separate task fits.** Start each fit with zero joint and base corrections. Use all qualifying episodes from just one task and test on the others. The left arm appears only in Sort, so compare episodes 0–48 with 49–99 instead. Omit the manual fingertip loss because the original training labels cover only Lift right and Sort left. All fits still share the upstream lens, jaw, table and robot assumptions. The pooled fit without labels isolates the effect of this omission.
3. **Sensitivity.** Fix one angle at a time and refit the remaining variables. Score on 129 right and 19 left reserved closures. The fixed-center test sweeps each joint around the original fit and through zero. Both camera models include a denser elbow sweep and a zero test for all joints. The wider-bound check relaxes all angle and horizontal base limits to ±25° and ±25 mm on the full training split. It changes neither elbow estimate by 0.01°.

Pinch error is the median horizontal distance from the modeled pinch point to the cube's **initial** center at a jaw threshold crossing. Cubes can move before then. Wrist error is the median across frames of the mean absolute silhouette error in 16 directions, with one-sided treatment at clipped edges. This differs from the older cube-center metric. These are geometric comparisons on an archive already used in development. No live motion or policy rollout was performed.

## Which estimates hold up?

The right elbow changes from −10.89° to −7.89° when the camera center can move. Both explain the held-out pinch location almost equally well (6.95 vs 6.97 mm). Even −6° and −10° yield 6.83 and 6.86 mm when the other parameters are allowed to compensate. Setting the elbow to zero worsens the error by 3.79 mm with a fixed center or 1.24 mm with a movable one. Both zero fits push wrist flex to its −10° bound. This comparison therefore depends on the allowed range of wrist compensation.

The original fixed-center elbow reaches its −12° bound in 50 of 500 resamples. Its correlations with shoulder lift and wrist flex are −0.91 and −0.95. The fitted arm can trade elbow rotation against both neighbors. Removing fingertip labels changes the elbow to −6.78° and gives 6.24 mm on the same validation split. This is further evidence against treating the narrow bootstrap interval as a physical measurement.

| Joint | Right arm | Left arm |
|---|---|---|
| Pan | Consistently negative. Modest pinch effect. | Consistently negative. Setting it to zero worsens wrist agreement by 6–8 px. |
| Shoulder lift | Direction changes across tasks. Weak independent evidence. | Both resample intervals include zero. Closely coupled to elbow. |
| Elbow | Negative across all tasks and camera fits. Magnitude uncertain. | Negative in both sessions. Zero slightly improves pinch distance while worsening image agreement. |
| Wrist flex | Consistently negative but coupled to elbow and lens placement. | Direction changes with assumptions. Weak evidence for the original positive value. |
| Wrist roll | Highly dependent on camera placement. Near-zero pinch effect. | Camera-dependent and differs by about 5° between sessions. |

For a better physical estimate, measure the wrist lens center relative to the gripper and the base position relative to the tape independently. A side view of the upper arm and forearm at several known encoder poses would directly constrain the elbow. More resamples of the same archive cannot resolve the shared geometric ambiguity.

## Reproduction

From the repository root with Python 3.12, NumPy, OpenCV and SciPy (tested with SciPy 1.16.3), run the following. The first command uses four workers and regenerates the JSONL results. The second validates the saved fits and rebuilds the appendix with NumPy alone.

```sh
VECLIB_MAXIMUM_THREADS=1 python console/uncertainty.py
python console/summarize.py
```

[Geometry inputs](geometry.npz) contain derived numerical measurements, model geometry and the two starting points. [Export](export_geometry.py) documents how they were obtained from the local prior analysis in `runs/console-v2/ta-alignment`. That historical workspace is only needed to rebuild the input archive. [Geometry](geometry.py) implements the original forward kinematics and residuals. [Experiment driver](uncertainty.py) uses seed 12162026 plus the resample index. It warm-starts the resamples and sensitivity checks, so other local minima may exist.

[Original-center results and task fits](fits.jsonl) · [Alternative camera and assumption checks](alternate.jsonl) · [Summary generator](summarize.py)

Each JSON line contains side, experiment, key and result. The parameter vector contains five joint offsets in degrees, three base shifts in mm, three wrist center shifts in mm, three optical rotation components in degrees, 100 times the log focal ratio and a delay in frames. The validation pair gives pinch mm then wrist px. Compare validation metrics across models since the training loss includes different residuals and regularization.
