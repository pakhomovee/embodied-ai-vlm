# Home Copy • measuring the pickup and release

The [refined simulator](home-copy-refined.md) reproduces all five pickups. The largest remaining error happens **as the fingers open on blue**. There is little clearance above the table. The wrist video indicates a turn of about 16° while the cube settles. Replay predicts less than 1°. The phone view also shows a large turn. A good final position alone would miss this failure.

## Reproduce the comparison

From the repository root, with the Home Pilot recordings present, run

```bash
uv run --locked --with scipy python -m scripts.home_copy_tracking
uv run --locked --with scipy python -m scripts.home_copy_tracking 3b 5
```

The first invocation runs all five cube recordings. The second selects two. SciPy is only required for the offline analysis. Results under `output/home-copy-sim/` include

- `tracking-<take>.json` with phase errors, frame counts and release estimates.
- `wrist-<take>.npz` with video frame index, estimated exposure time in seconds, camera transform, fitted cube pose, confidence measurements, valid mask and jaw intervals.
- `physical-tracking-<take>.npz` and `refined-tracking-<take>.npz` with camera, cube pose, three contact flags and valid mask on the same rows. Only compare rows valid in both arrays.

The pose columns are table-frame x, y, z in mm followed by intrinsic Z, Y, X angles in degrees. The camera matrices map OpenCV camera coordinates in mm into the table frame. A cube has 24 equivalent orientations. Use the rotation distance in `orientation_error` for a full pose comparison and wrap planar headings modulo 90°.

## Measured vs simulated

The table uses the same initial phone outline and transmitted motor commands for both simulations. Each number is the equal-weight average of five per-take means. Errors are between the observed and predicted cube in the respective wrist camera frames. This includes uncertainty in the camera mount and timestamp. The refined profile changes both the mount and the contact model.

| Interval | Physical center | Refined center | Physical orientation | Refined orientation |
| --- | ---: | ---: | ---: | ---: |
| Approach | 4.61 mm | 3.24 mm | 4.47° | 2.96° |
| Held | 3.43 mm | 2.61 mm | 7.15° | 4.36° |
| Opening | 4.08 mm | 3.06 mm | 7.01° | 4.22° |
| After | 5.22 mm | 3.05 mm | 6.30° | 5.05° |

For each take, estimate the lowest corner's clearance just before opening and the signed change in planar heading across the opening. All values are estimates. The real camera cannot reliably distinguish a 1–2 mm gap from a corner already touching the table.

| Take | Accepted / recorded | Wrist gap | Refined gap | Wrist turn | Refined turn | Refined center error while held |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 red | 1,015 / 1,351 | 7.8 mm | 6.6 mm | +1.7° | −0.4° | 3.56 mm |
| 3a green | 622 / 938 | 1.7 mm | 0.0 mm | −1.7° | −0.1° | 1.10 mm |
| 3b green | 672 / 892 | 1.6 mm | ≈0 mm | −1.7° | −1.9° | 2.75 mm |
| 4 yellow | 529 / 885 | 1.8 mm | 2.0 mm | −1.0° | −0.3° | 2.66 mm |
| 5 blue | 696 / 925 | 1.8 mm | 0.2 mm | −15.6° | −0.7° | 2.95 mm |

The two green recordings differ. Take 3b includes a regrasp and later finger contact. Its final heading error grows after the opening window. Blue was excluded from fitting the refined parameters. Its held center error increased from 2.10 to 2.95 mm, and orientation error after release increased from 12.0° to 15.1°. These data are six recordings on one setup including one free-motion take. The many video frames are highly correlated.

## How the estimates work

1. Fit the silhouette of one colored 29 mm cube in each usable wrist frame, including radial lens distortion and rounded corners. Reject truncated or weak fits. Resolve ambiguous face orientations by trying two initial tilts and comparing image edge support. No simulated cube pose enters this fit.
2. Compute the physical camera pose from interpolated measured joints, with the refined mount and a fixed 52.7 ms timestamp adjustment. The host logs arrival time. Exposure and encoder reads are not hardware synchronized. All fitted heights inherit calibration error.
3. Run the simulator from the measured initial arm state and initial phone outline. Sample the simulated wrist and cube at the nearest 240 Hz tick. Subsequent encoder values and image fits are used only to score this run.
4. Use measured jaw position below 18% for at least 250 ms as a grasp proxy. Exclude a closed start. Score the last 500 ms before the first closure, each closed interval trimmed by 250 ms on both ends, ±200 ms around the last opening, and 250–750 ms after that opening.
5. Compare the median minimum cube height 45–145 ms before the final opening with its median in the after window. Subtracting that local baseline reduces table-height bias. Compute the heading change between the same windows. This is a near-release measurement. Exact separation time, finger forces and instantaneous slip are unobserved.

Tracking can fail under occlusion, motion blur, partial silhouettes, or face ambiguity. The measurements are a diagnostic for the pilot's isolated cubes. They do not supply control signals to the simulator or policy.
