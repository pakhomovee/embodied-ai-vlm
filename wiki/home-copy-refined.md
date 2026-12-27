# Home Copy • command replay and release mechanics

For Evgenii’s home SO-101, use `--refined` or pass the profile to the simulator.

```python
from so101.simulator.home_copy import HomeCopy, REFINED

sim = HomeCopy(config=REFINED)
command = sim.state.copy()  # five joint angles in degrees, then jaw opening in percent
sim.step(command, ticks=8)  # 8 physics ticks at 240 Hz
```

The original default and [first calibrated profile](home-copy-dynamics.md) remain available. No live robot is needed. The replay starts with the first measured joint vector and an estimate of the resting cube from the initial phone image. It sends the saved follower commands at their recorded times on a 240 Hz clock. PhysX moves the arm and object. Later measurements and images are used for scoring only.

For wrist RGB observations, the optional [PHOTOMETRIC profile](home-copy-optics.md) adds calibrated lighting and uses the same physics.

## What changed

- Convert the floating-point targets back to the integer motor goals using the recorded bus calibration. Bound the friction state update and fit the drive against positions at the same tick used in replay. The offline drive approximation uses an implicit integration estimate. Final scores come from full simulation.
- Apply a 3° wrist-roll correction and revise the wrist camera mount. The correction is supported by projections of the fingers, workspace marks and wrist hardware. Estimate a 52.7 ms wrist arrival delay for image comparisons. This does not change command timing.
- Use a rounded 29 mm collision shape with flat faces and a 0.65 mm edge radius. Give both fingertip surfaces finite torsional friction patches. The moving pad has a 2,300 N/m spring and 3 mm travel. One set of parameters applies to every take. These are effective values inferred from motion, with no direct force measurements.
- Fit the projected outline of a resting cube instead of using a single assumed height for its color centroid. Apply this separately to the initial and final phone frames. This estimator expects a single visible cube at table height.

## Paired comparison

Both profiles use the **same starting pose, scoring method and camera timing** in this audit. The earlier report used different camera and pose estimates. Compare within each report. Lower errors are better. Means weight each take equally.

| Measurement | Physical | Refined |
| --- | ---: | ---: |
| Arm mean absolute error, 6 takes | 0.086° | 0.077° |
| Tool distance from encoder-derived pose | 0.631 mm | 0.572 mm |
| Jaw error, percentage points | 0.113 | 0.082 |
| Jaw error during holds, 5 cube takes | 0.238 | 0.143 |
| Wrist image error on approach | 19.2 px | 10.9 px |
| Wrist image error while held | 11.8 px | 6.0 px |
| Wrist image error after release | 17.4 px | 9.7 px |
| Final horizontal position error | 3.50 mm | 2.81 mm |
| Final yaw error, modulo 90° | 5.51° | 5.34° |

Tool distance uses the same kinematics for measured and simulated joints. Absolute accuracy in the world can be worse. Wrist errors compare the projected hull center with the visible colored hull in 76 approach, 599 carry and 77 release frames. Both camera calibration and motion affect the result. Occlusion and exposure timing contribute uncertainty.

| Take | Final position error, mm | Final yaw error | Notes |
| --- | ---: | ---: | --- |
| 2 · Red | 4.83 → 1.58 | 5.59° → 1.48° | Much less slip during carry |
| 3a · Green | 3.17 → 3.08 | 1.31° → 1.04° | Reproduces a placement miss about 89 mm from target |
| 3b · Green retry | 3.40 → 3.33 | 7.27° → 7.72° | Regrasp and a later nudge. Held image error increased from 5.2 to 10.4 px |
| 4 · Yellow | 3.81 → 3.98 | 1.03° → 1.90° | Both endpoint measures worsened slightly |
| 5 · Blue | 2.29 → 2.07 | 12.36° → 14.56° | Held out. Grip error increased from 0.10 to 0.22 percentage points |

The arm fit uses takes 1, 2, 3a, 3b and 4. The jaw drive fit uses only free motion in take 1. Contact and camera choices were developed on the non-blue takes. Blue was excluded from fitting and parameter selection, although earlier results were available. It is one held-out example. Refitting with each color excluded gave arm errors of 0.078° to 0.091° on its omitted takes. Contact settings stay fixed in that check.

## What happens at release

All six sustained grasps were detected, including the green regrasp. Real contact uses jaw opening below 18% for at least 250 ms, excluding an initially closed jaw. Simulated contact requires impulses on both fingers for at least 250 ms. Mean absolute start and end timing discrepancies changed from 23 and 13 ms to 15 and 14 ms. The real encoder interval is about 40 ms, so these estimates have limited precision.

During the longest hold, excluding 300 ms at each end, the mean per-take 95th percentile change in cube orientation relative to the hand fell from 4.77° to 0.38°. This measures simulated stability. Real slip remains possible.

The table below separates simulated landing from subsequent motion. Height is the lowest corner of the enclosing sharp box at the last sustained pinch. Small negative values from edge rounding are shown as zero. Landing ends at the first 100 ms with no finger impulse and less than 0.15 mm and 0.3° of movement after table contact. Position changes are horizontal distances.

| Take | Gap at release | Until support | Landing motion | Subsequent motion |
| --- | ---: | ---: | ---: | ---: |
| 2 | 6.09 mm | 33 ms | 1.43 mm, −0.53° | 0.00 mm, 0.00° |
| 3a | ≈0 mm | 0 ms | 0.61 mm, −0.09° | 0.03 mm, 0.00° |
| 3b | ≈0 mm | 0 ms | 0.48 mm, −1.72° | 4.64 mm, −5.25° |
| 4 | 1.76 mm | 17 ms | 0.27 mm, −0.26° | 0.00 mm, 0.00° |
| 5 | ≈0 mm | 4 ms | 1.68 mm, −0.70° | 0.01 mm, 0.00° |

The largest rotation errors happen near the table. In 3b the fixed finger touches the cube again after settling. In 5 wrist footage shows a quick turn during opening that simulation largely misses. Avoid relying on the simulator alone for precise post-release orientation or for predicting success on unseen hardware.

## Reproduce

Use the [project setup](home-copy-simulator.md) and the six home pilot recordings. Run from the repository root. The movie requires FFmpeg. The Sobol sweep and refit require SciPy. The refit also uses a C++17 compiler.

```sh
python -m scripts.home_copy_replay --refined 5
python -m scripts.home_copy_movie --refined 5
python -m scripts.home_servo_audit --refined
python -m scripts.home_servo_audit --refined --legacy-init
python -m scripts.home_copy_sensitivity --power 4 --workers 4
python -m scripts.home_servo_fit --refined --fold all
PYTHONPATH=tests:src:. python -m unittest test_home_refined test_home_servo test_home_copy_sim test_home_copy test_simulation
```

The audit writes `output/home-copy-sim/refined-audit-*.json`. The alternate initialization uses centroid starts for both profiles and still scores with outlines. Fitted candidates go to separate files and leave the installed profiles unchanged. The movie propagates commands. The separate `home_copy_sim --compare` utility is a static camera check at measured joint positions.

The sensitivity check perturbs initial X and Y by up to 2 mm and yaw by up to 4°. A lift of at least 10 mm ending within 10 mm of the original observed position occurred in 28/30 → 30/30 single-axis tests and 75/80 → 78/80 simultaneous Sobol shifts (seed 2027). These are synthetic stress tests of the same five takes. No real trajectories at the shifted starts were recorded.

See [wrist video measurements](home-copy-tracking.md) for the cube trajectory, release clearance and rotation through the opening.
