# Full-frame comparison of the top and wrist cameras

[December 17 checker recovery and measured-joint diagnostics](diagnostic-replay.md)

[Open the comparison](station-views.html) · [Measured errors](../../runs/sensor-render/station_8490/summary.json) · [Pickup boundaries and poses](../../runs/sensor-render/pickup.csv)

**Neither camera passes a seamless image comparison.** The top image still shows displaced arm outlines, a different cable path and unmodeled surfaces. The wrist image still shows differences in cube angle, vertical position, printed face and shadows. Reset center accuracy alone misses these errors.

## Inspect the gap

The comparison starts on the actual simulator policy render. Select **Previous render** to keep the calibrated top position and see the previous appearance. **Path traced** uses a separate offline Mitsuba render with 64 samples per pixel and area lighting. **Difference** shows bright regions where the recording and simulation disagree. **Overlay** helps locate displaced edges. These modes only change the comparison display. The policy receives independent simulated frames with no recorded pixels, reference masks or frame-specific offsets.

For Sort 43, choose Right wrist and Right pickup. At frame 76 the recorded red region starts around row 274 in the central column. The simulated red region starts at row 207. The fitted slope of the boundary across the middle 111 columns is −1.1° in the recording and +8.7° in the render. Six frames later the two boundaries are 88 pixels apart. A single time shift cannot explain the persistent tilt. Jaw contact, object pose, motion tracking and optics remain confounded.

| Pickup | Frame | Recorded / simulated row | Recorded / simulated slope |
|---|---:|---:|---:|
| [Sort 43 right](../../runs/sensor-render/sort-43-right.jpg) | 76 | 274 / 207 | −1.1° / +8.7° |
| [Sort 43 left](../../runs/sensor-render/sort-43-left.jpg) | 179 | 274 / 183 | +3.8° / −2.2° |
| [Sort 68 right](../../runs/sensor-render/sort-68-right.jpg) | 110 | 390 / 349 | 0.0° / −5.0° |
| [Sort 68 left](../../runs/sensor-render/sort-68-left.jpg) | 245 | 254 / 205 | 0.0° / −0.7° |

Each strip shows recorded frames above simulated frames sampled across 0.8 seconds. The measurement tracks the largest visible colored contour. Printing, shadow and occlusion can change this boundary. It is an image-space diagnostic, not a measured physical angle.

## Changes in both station profiles

- The top camera now renders an intermediate 1280 × 960 image covering the useful optical rays, filters it and resamples to 640 × 480. The old intermediate projection used about 340 horizontal source pixels. The output rays remain unchanged. The field of view must be read from the final remap.
- The room lighting has softer boom shadows. A depth-based contact shading term, gentle exposure gradient and approximate overhead reflection reduce flat areas. The servo housing material, wire diameter, clips and wrist loop are more consistent with the photos. The cables still follow rigid links.
- The tabletop atlas uses 16.5 mm visible tape based on the walkthrough measurements. Centerlines, scoring zones, physical table and camera poses stay fixed. The nominal task geometry still uses 18 mm.
- Wrist cameras use bounded exposure metering, a tone curve, near-surface shading and depth-dependent focus. Metering has no temporal memory. Real exposure lag, lens distortion, noise and motion blur still require calibration.
- Pausing the viewer with `--path-traced` now refines mounted views too. Navigation and live observations use the faster renderer. Path tracing improves some contact shadows but does not guarantee closer images. Across 26 example views per profile, the mean absolute errors were 27.1 / 27.0 for policy rendering and 31.6 / 31.6 for path tracing on 8490 / 8491 respectively.

## Dynamic evaluation

Station 8490 was tested on 50 reserved episodes across Lift, Stack and Sort. This is an internal regression check. The same split was previously inspected and used during rendering development. The second profile was checked on the four illustrative demos. The full 1,120-pair comparison below applies to 8490 only.

| Stream | Pairs | Mean absolute channel error, previous → current | 90th percentile column error, previous → current |
|---|---:|---:|---:|
| Top | 440 | 21.63 → 20.72 | 37.05 → 37.79 |
| Wrists | 680 | 40.23 → 36.41 | 58.89 → 56.63 |
| All | 1,120 | 32.92 → 30.25 | 50.31 → 49.23 |

Each error is in 8-bit levels. For each frame, the column statistic measures the 90th percentile of the 640 vertical strips' mean absolute differences. It estimates how often a split falls in a visibly mismatched area. The table averages this statistic over frames. 792 frames improved in full-frame error. Top column error worsened, and mean wrist gradient discrepancy rose from 2.08 to 2.18. Neither policy success nor real-world pickup accuracy has been established.

The next useful measurement is simultaneous gripper, target and cube pose through closure with calibrated cameras and encoder timestamps. Track each visible cube corner through initial contact and lift, then test whether the same hand–eye transform reproduces the jaw and cube edges in both views. The fixed printed-face assumption and contact model are especially important to test.

## Reproduce

Use the project environment with the local demo archive, SAPIEN, and the optional ray tracing dependencies. The script runs short processes to limit Vulkan descriptor pool fragmentation.

```sh
.venv/bin/python -m scripts.station_tape_mesh
.venv/bin/python -m scripts.verify_sensor_render original
.venv/bin/python -m scripts.verify_sensor_render current
.venv/bin/python -m scripts.report_sensor_render
.venv/bin/python -m scripts.inspect_wrist_pickup
.venv/bin/python -m scripts.render_sensor_pairs
.venv/bin/python -m scripts.view_ta --setup station_8490 --task sort --episode 43 --path-traced
```
