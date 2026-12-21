# TA overhead camera comparison

The front stream is the overhead image. **Lift and Stack share a framing error. The current simulator places the center tape crossings about 33 pixels too low.** Sort has two distinct views. The two rightmost panels of the viewer use the same recorded arm readings and differ only in the virtual front camera pose.

[Open the comparison viewer](../../runs/console-v2/ta-front-review/front-comparison.html) · [Watch the Lift replay](../../runs/console-v2/ta-front-review/lift-front.mp4) · [Measurements](../../experiments/records/ta-front-comparison.json) · [Comparison code](../../scripts/compare_ta_front.py)

## Geometry in the recorded and rendered pixels

I compared the [bundled Lift video](../../guidance/track1_robot_console/data/eai/lift/videos/observation.images.front/chunk-000/file-000.mp4) with episode 0 in the [original archive](../../dataset/lerobot-v3/real). Both have 191 frames at 640 × 480 and 30 Hz. The median per-frame absolute channel difference is 0.49 on a 0–255 scale. I used the package frames directly and paired them with the archive joint readings. The other clips are from the archive.

I measured black-tape centerline crossings at reset in all 250 episodes. Four crossings were readable in 249. Sort episode 0 was overexposed. The largest adjacent change in horizontal framing was between Sort episodes 48 and 49. The mean crossing position shifts about 27 pixels to the right. Camera movement, crop and tape displacement could all contribute.

The trial fit changes only the six pose parameters of a virtual camera. It holds the supplied intrinsics, distortion, layout and tape width constant. The following errors come from detecting the same tape bands in fresh SAPIEN renders and comparing them with median held-out reset coordinates. Each number is the root mean squared 2D distance over four intersections. Positive image X points right and positive Y points down.

| Group | Fit / test resets | Current error | Trial error | Current mean shift (X, Y) |
|---|---:|---:|---:|---:|
| Lift | 39 / 11 | 34.7 px | **2.2 px** | −6.9, +32.8 px |
| Stack, using the Lift fit | 0 / 100 | 34.7 px | **2.1 px** | −6.6, +32.9 px |
| Sort 0–48 | 38 / 10 | 36.5 px | **2.3 px** | +32.4, +13.8 px |
| Sort 49–99 | 41 / 10 | 20.8 px | **2.2 px** | +4.6, +18.2 px |

The test split excludes the package clip and episodes whose index gives remainder 3 when divided by 5 from fitting. All Stack episodes were reserved. The Sort boundary was identified from the archive, so this is a retrospective split. The trials used distinct poses for the two Sort groups. Applying the Lift fit to early Sort actually increases the calculated median projection error from 37.9 to 43.6 pixels.

I also sampled the held-out clips every half second after reset. In 2,005 of 2,154 sampled frames all four crossings were detected. Median trial **projection** errors were 0.60, 0.65, 1.13 and 0.81 pixels respectively. The raster errors above include rendering and band detection. Measurements on repeated frames are correlated. Independent scans of the crossbars at image X = 320 agree within 1.5 pixels after the fit. The outer vertical rail at Y = 220 still misses by 3.5–6.5 pixels. For Lift and Stack the outer rail error grew from 4 to 6 pixels.

The nominal lens is 407 mm above the table and points straight down. Holding optics fixed gives effective heights around 382 mm and tilts of 7.3° for Lift/Stack, 1.4° for early Sort and 3.1° for later Sort. These values depend on assumed dimensions, focal length and distortion. They are unsuitable as physical mounting instructions.

## What this could mean for a grasp

In the package reset, mapping the red silhouette center onto a plane 15 mm above the table yields a depth of 210 mm from the near edge with the nominal camera and 231 mm with the trial camera. This **roughly 20 mm difference** matters on the scale of a 30 mm cube. It illustrates how two models interpret the same pixel. It neither measures the true cube coordinates nor establishes a 20 mm policy error.

The [viewer](../../runs/console-v2/ta-front-review/front-comparison.html) shows eight times each for Lift 0 and 8, Stack 13, and Sort 43 and 68. Reset cube positions are estimated from the real silhouettes using the trial camera. Both renders share those estimates, with approximate yaw and independently seeded cube markings. The fitted cube centers therefore provide no independent validation. The motion views omit simulated cubes because there is no recorded 3D trajectory. All simulated views use the calibrated degree and jaw conversion. This is a kinematic comparison, with no physics stepping between recorded poses, no policy inference and no robot access.

## What the camera fit leaves unresolved

- **Raised arm and wrist hardware.** Across 11 visible black board centers marked by hand, the median distance to the projected center of the corresponding white carrier was 52.3 px with the current view and 34.5 px with the trial. For example, inspect Lift 0 at frame 136 (4.53 s), Stack 13 at frame 84 (2.80 s) and Sort 68 at frame 212 (7.07 s). The carrier center is approximate. Mesh placement, pose and video synchronization, joint zeros and lens effects are confounded. These observations contain only one clearly marked left board.
- **The visible board and the virtual wrist lens differ.** The [renderer](../../src/so101/simulator/cameras.py) draws a board behind the virtual wrist optical center. The gripper mesh also contains a carrier farther up the hand. Its pale seat is conspicuous in the renders where the real board is dark. The wrist image calibration alone does not align the appearance of the hand seen from above.
- **Lens edges.** I took each pixel's source ray from the current inverse sampling map and projected it forward using the supplied polynomial. The return error exceeds 5 px for 10.77% of the image and 56.78% of the outer 40 columns on both sides combined. None of the central half-width by half-height region exceeds 5 px. This diagnostic measures internal lens consistency. It cannot measure physical distortion error. The training branch at `888a77f7` uses a different edge extension, so these percentages apply to this checkout's renderer.
- **Appearance.** In the package reset, two patches at X = 330–409, Y = 160–194 and 225–259 have median grayscale 158 and 209. The boom casts a strong shadow. The current render gives 220 and 221. Among eight reset cubes the median HSV saturation was 152 in recordings and 194 in current renders. Their median simulated-to-recorded projected area ratio was 0.90. This small sample is sensitive to color thresholds and visible faces.

## Reproduce

Run from the repository root with the archived TA files, project environment, FFmpeg and SAPIEN graphics support. Omit `--render` for the geometry-only pass. The [viewer template](../../scripts/ta_front_view.html) is populated with locally rendered and recorded frames. Outputs stay under `runs/console-v2/ta-front-review`.

```sh
PYTHONPATH=src:. scripts/h0/.venv/bin/python -m scripts.compare_ta_front --render
```

This comparison leaves the [calibrated simulation](ta-calibration.md), home calibration and MT-06 release unchanged. For a first simulator update, test a shared Lift/Stack pose and both Sort views, then validate the outer lens map and the visible board position independently. Keep the existing nominal view for comparison.
