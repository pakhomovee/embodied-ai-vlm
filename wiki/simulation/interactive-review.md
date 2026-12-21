# Explore the simulator

## Fly around a TA scene

From the repository root with [graphics support](../../README.md#simulation-smoke-test), run one of these commands. The viewer selects `setup=ta_refined` automatically. Seeded scenes need no demonstration archive, model, physical cameras or robot.

```sh
uv run --locked python -m scripts.view_ta --task sort
uv run --locked python -m scripts.view_ta --task stack --seed 3
uv run --locked python -m scripts.view_ta --task lift --seed 7
```

![Free camera above the two-arm Sort scene, including the overhead boom and all three taped zones](figures/ta-overview.png)

The initial scene is stationary. Click the window to focus it. Navigation moves the inspection camera and leaves the simulated robot and calibrated cameras in place.

| Control | Action |
|---|---|
| **W/S**, **A/D** | Fly forward or back, strafe left or right |
| **Q/E** | Move down or up |
| Left drag | Look around from the current position |
| Shift + left drag | Orbit the target |
| Right drag | Pan in the image plane |
| **+** or **−**, mouse wheel | Move closer to or farther from the target |
| **R** | Restore the starting view |
| **0**, **1** | Free camera, overhead camera |
| **2**, **3** | In Sort, left and right wrist. In Lift and Stack, **2** selects the right wrist. |
| **Esc** | Exit |

For a still image, append `--snapshot scene.png`. This renders the opening view and exits without opening a window. A working graphics driver is still required.

## Record and path trace a flight

Use a fresh filename for each take. Click the viewer, frame your starting shot, press **V**, fly, then press **V** again to save and exit. **Esc** also saves an active take. The recorder samples the free camera in a stationary seeded or articulated walkthrough scene. It saves elapsed seconds, eye position in metres, yaw and elevation in radians. Switches to fixed cameras are disabled during recording.

```sh
uv run --locked --extra raytrace python -m scripts.view_ta --task sort --record-flight runs/flights/take.jsonl
uv run --locked --extra raytrace python -m scripts.render_flight runs/flights/take.jsonl runs/flights/take.mp4 --samples 64
```

The second command requires FFmpeg with libx264. It rebuilds the scene from the recorded settings and renders with Mitsuba area lights. Keep the same assets and configuration for repeat renders. Output defaults to 1152 × 720 at 24 fps with 32 samples per pixel and 75 ms of smoothing. Use `--smooth 0` for direct linear interpolation or `--height 1200` for 1920 × 1200. Pauses count toward the video duration.

For the detailed camera hardware, cables, textured boards, table and printed cubes in the [Station 8491 walkthrough](walkthrough-reconstruction.md), render a seeded flight with the station override. This retains the camera path and seeded layout and turns the printed cube faces upward. The default uses the original setup, which has simpler geometry for `ta_refined` even with path tracing enabled.

```sh
uv run --locked --extra raytrace python -m scripts.render_flight runs/flights/take.jsonl runs/flights/take-station.mp4 --station station_8491 --samples 128
```

## Fly during a demonstration

With the [original LeRobot v3 release](../data/README.md) in `dataset/lerobot-v3/real`, replace the seed with an episode number. The viewer reads joint data and saved cube estimates, so the video files are optional.

```sh
uv run --locked --extra lerobot-data python -m scripts.view_ta --task lift --episode 0
uv run --locked --extra lerobot-data python -m scripts.view_ta --task stack --episode 38
uv run --locked --extra lerobot-data python -m scripts.view_ta --task sort --episode 98
```

Playback starts paused. **Space** plays or pauses and **.** advances one recording interval. You can fly or switch cameras while paused. A terminal result freezes the scene. The [viewer](../../scripts/view_ta.py) and [batch verifier](../../scripts/replay_ta_fixed.py) use the same physics loop and stop at the same tick. The display rate depends on rendering speed.

Episode numbers start at zero. Lift has 50 episodes and Stack and Sort each have 100. In Stack 38, watch red settle about 9.6 mm off center. In Sort 98, both cubes reach their zones even though only one arm earns transport credit. [Verified results and scoring](ta-refined.md)

## Inspect the path-traced Lift reconstruction

Open the viewer to move around the station, inspect what each robot camera sees, or compare lighting at a fixed pose. The default opens seed 3 at verified two-jaw contact under the overhead light. SAPIEN supplies the posed geometry and camera calibration. Mitsuba path traces new views on the selected backend (Metal on the project Mac, CUDA on compatible NVIDIA hosts, LLVM on CPU-only hosts) and keeps recently refined images in memory. The pose stays fixed while you inspect it.

## Launch

From the repository root on the project Mac, use the same MoltenVK and LLVM settings as the offline reconstruction.

```sh
export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
export DRJIT_LIBLLVM_PATH=/opt/homebrew/opt/llvm/lib/libLLVM.dylib
uv run --locked --extra raytrace python scripts/review_lift.py
```

To inspect the approach with warm and cool lights already active, append `reference_phase=approach review.rig=mixed`. The available phases are `reset`, `approach`, and `contact`. The scripted approach and contact poses require seed 3.

## Window controls

| Input | Effect |
|---|---|
| Left-drag | Orbit around the focus point. |
| Right-drag | Pan the focus point across the current view. |
| **+** or **=**, **−** | Move closer or farther in the orbit view. |
| **F**, **W**, **O** | Switch to calibrated front, mounted wrist, or free orbit. The front image includes the course lens distortion. |
| **L** | Cycle overhead, side, mixed-color, and backlight rigs while preserving the viewpoint. |
| **H** | Start refinement immediately. If it is already running, it continues from its current batch. |
| **Q**, **Esc**, or close window | End the review. |

Click the window to focus it and use unshifted letter keys. Free-camera movement returns to orbit. The footer identifies the pose, view, lighting and samples per pixel. Position the camera using the fast preview. After the view is still for 0.6 seconds, refinement begins automatically. Wait for the footer to show the full sample count before judging grain or the cube marking. Navigation is processed between sample batches. An exact return to a cached view restores the refined pixels immediately. Press **L** at the same viewpoint to see how highlight and shadow placement change.

## Configuration

[Review preset](../../configs/review_lift.yaml) · [Capture settings, source evidence and comparison images](reconstruction.md)

| Hydra key | Meaning |
|---|---|
| `review.rig` | Initial light family from `renderer.rigs`. |
| `review.preview_samples` | Samples per pixel when moving or changing views. Defaults to 4. |
| `review.cpu_workers` | Worker count for the LLVM CPU renderer only. `auto` uses CPUs available to the process; set a positive integer to reserve capacity for other programs. |
| `review.refine_idle_seconds` | Seconds to wait after showing a preview before automatically refining it. |
| `review.cached_frames` | Maximum refined frames retained in memory. The least recently viewed frame is evicted first. Default 24, about 21 MiB of RGB at 640 × 480. |
| `review.focus_m` | Initial orbit target in the table world frame, in metres. |
| `review.distance_m` | Initial camera distance from the orbit target, in metres. |
| `review.yaw_deg` | Initial azimuth of the eye about the target, measured from world +x toward +y. |
| `review.elevation_deg` | Initial angle of the eye above the horizontal plane. |
| `review.fovy_deg` | Free camera’s vertical field of view. The two robot cameras use their own calibration. |

The viewer inherits `renderer.samples` (128 by default), `renderer.denoise_strength`, all light rig definitions, and the fitted front pose from the reconstruction preset. For native-resolution raw and denoised PNGs, the real/reference comparison, or a record of the joint and camera poses, use the [offline capture command](reconstruction.md#reproduce).

## Refinement timing

These measurements used LLVM. For current GPU selection and verification, see the [renderer guide](gallery.md#which-device-renders-the-images).

On the project M4, the CPU backend initially selected four workers. With the overhead rig at seed 3 contact, mean front render time over two warmed runs fell from 6.18 s with four workers to 4.07 s with ten. Wrist render time fell from 9.55 s to 5.38 s. These measurements cover the 128-sample render and RGB conversion; denoising and window updates add a small additional cost. Both raw views matched across worker counts, and both denoised views matched their pre-optimization references pixel for pixel.
