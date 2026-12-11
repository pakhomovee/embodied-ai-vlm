# Inspect the Lift reconstruction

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
