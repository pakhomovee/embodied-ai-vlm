# First Lift reconstruction

[Open the interactive reconstruction](interactive-review.md) to orbit the frozen station and switch between the front and wrist cameras under each light rig.

The reference capture uses the SAPIEN seed 3 scene and Mitsuba 3.9.1’s LLVM CPU path tracer. SAPIEN’s native Vulkan ray-tracing shader reported an unsupported GPU on the M4/MoltenVK configuration. The exporter reads the posed render meshes, triangles, UVs and cube print texture from the live scene. Both cameras observe one physics state. The front path uses a square-pixel intermediate film, compensates for the different horizontal and vertical focal lengths, and applies the course distortion map once.

![Real front and wrist frames at indices 0 and 90, followed by raster and path-traced seed 3 views](figures/reconstruction-reference.jpg)

Columns one and two are from the paired real Lift recording. The two simulated columns have the same seed and pose. The real and simulated cube and wrist poses differ. The path-traced column uses the overhead area light and mild image denoising. The raster column uses the gallery-style directional light. This comparison therefore includes both renderer and illumination changes.

## Camera registration

Six tape centerline intersections were manually marked on the native 640 × 480 front frame 0. OpenCV pose estimation used the four intersections of the two internal rails with the crossbars, the Figure 2 geometry and the supplied native lens calibration. Two intersections on the outer rail nearest the divider were held out. Their centers are less sharply defined, particularly near the arm.

| Front pose | RMS on four fit points | RMS on two held-out points |
|---|---:|---:|
| Figure 2 nominal pose | 35.4 px | 24.1 px |
| Fitted reconstruction pose | 1.0 px | 4.7 px |

This is a spatial check on one recording. The effective optical height is 0.383 m versus the handout’s 0.407 m. Camera pose, tape placement and lens error can trade off in a single planar fit. The fitted pose lives in the reconstruction config. The ordinary Gallery and Lift use the course pose. In the generated registration overlay, green crosses are annotations, red rings are nominal projections, and cyan rings are fitted projections.

## Lighting, material and contact results

![Same two-jaw contact under overhead, side, mixed warm/cool and backlighting](figures/reconstruction-contact.jpg)

Each column uses the same cube and arm transforms with a different finite rectangular emitter arrangement. The emitter settings and surface roughnesses are estimates. The tabletop, tape, painted block and robot hardware have separate roughness settings in the path tracer. The cube has a modeled 0.45 mm visual chamfer and a printed numeral. The original pilot sheets above show the earlier wrist-derived marking. The current material uses the [Figure 3 catalogue outline](appearance.md#image-derived-assets). The original box collider sets physical contact.

The four rigs are fixed reference conditions. Rendering comparisons are available at reset, approach and first bilateral jaw contact. The contact capture stops only when both jaw links have a nonzero contact impulse above the configured threshold on the same step. The tested closing and raising motions did not produce a stable lift. These captures are suitable for inspection and lighting comparisons. A successful demonstration and a lighting-robust policy remain open.

| Samples per pixel | Median wall time for one front/wrist pair | Overhead mean absolute difference from raw 128-sample reference, front / wrist |
|---|---:|---:|
| 4 | 1.0 s | 18.7 / 28.1 |
| 32 | 3.6 s | 7.2 / 11.0 |
| 128 | 14.5 s | reference |

Differences are in eight-bit RGB levels on the frozen reset state. Timings cover per-camera rendering, conversion and image writes on this host after scene construction. The 4- and 128-sample runs also wrote denoised copies. Low sample counts leave visible grain, especially on the wrist image. The pilot uses 128 samples for inspection. Recorded shortcomings include the close-up glyph softness, front-image border curvature, incomplete gripper framing and approximate wrist response. No exposure or roughness measurement was recovered from the real camera.

## Reproduce

On this Mac, set the renderer environment before running the commands below.

```sh
export VK_ICD_FILENAMES=/opt/homebrew/etc/vulkan/icd.d/MoltenVK_icd.json
export DRJIT_LIBLLVM_PATH=/opt/homebrew/opt/llvm/lib/libLLVM.dylib
uv run --locked --extra raytrace python scripts/reconstruct_lift.py reference_phase=contact output=runs/reconstruction/contact
uv run --locked python scripts/compare_reconstruction.py runs/reconstruction/contact
```

Each run writes raw front and wrist PNGs per rig, optional denoised copies, the raster reference, the resolved YAML, joint positions, cube and optical poses, actual bilateral jaw contacts and per-rig timings. The comparison command adds the real/rendered sheet, lighting sheet, registration overlay and landmark error report. [Capture config](../../configs/reconstruct_lift.yaml) · [Path-tracer settings](../../configs/renderer/path_traced.yaml)

| Hydra key | Meaning |
|---|---|
| `reference_phase` | Select reset, approach or contact. The scripted poses apply to seed 3. |
| `grasp.approach`, `grasp.descend`, `grasp.close` | Absolute right-arm joint targets in URDF active joint order, radians including the gripper. |
| `grasp.ramp_steps`, `grasp.hold_steps` | Physics steps to interpolate to each target and hold it. |
| `grasp.jaws`, `grasp.min_contact_impulse` | Required jaw link names and minimum per-point impulse magnitude used to identify contact. |
| `renderer.backend` | Shared path-tracing backend. Values are `auto`, `mitsuba_cuda`, `mitsuba_metal`, and `mitsuba_llvm`. The published M4 reference uses LLVM. SAPIEN supplies the raster reference and interactive viewer. |
| `renderer.samples`, `renderer.batch_samples`, `renderer.pixel_seed` | Total path samples per pixel, maximum per batch, and initial Monte Carlo seed. Batches accumulate in linear radiance. |
| `renderer.path_depth` | Maximum path depth passed to the Mitsuba path integrator. |
| `renderer.denoise_strength` | Strength of OpenCV non-local means on display RGB. Positive values save filtered copies alongside raw captures. |
| `renderer.environment_rgb` | Constant background/environment radiance, linear RGB. |
| `renderer.aim_m` | World-space point on the station toward which area sources face. |
| `renderer.rigs.<family>[i].position_m` | Center of emitter i in table world coordinates, metres. |
| `renderer.rigs.<family>[i].size_m` | Full emitting rectangle width and height, metres. |
| `renderer.rigs.<family>[i].radiance` | Relative emitted radiance in linear RGB. |
| `renderer.roughness.{tabletop,tape,block,hardware}` | Principled material roughness for each visual surface class. |

## CUDA rendering

On an NVIDIA host with SAPIEN Vulkan support, a compatible NVIDIA driver with OptiX, and a Mitsuba wheel offering `cuda_ad_rgb`, require CUDA explicitly for high-fidelity data generation. Run from the repository root:

```sh
uv run --locked --extra raytrace python scripts/reconstruct_lift.py renderer.backend=mitsuba_cuda output=runs/lift-cuda
```

Look for `Mitsuba path tracer: cuda_ad_rgb` at startup and `"backend": "cuda_ad_rgb"` in the output `state.json`. The explicit CUDA setting raises an error if CUDA is unavailable. The same override applies to `gallery.py --raytraced`, `render_collection.py --raytraced` and `review_lift.py`. Omit the backend override for automatic selection in CUDA, Metal, then LLVM order. The selector checks variant availability, the device driver, and an actual ray intersection. `mitsuba_llvm` pins the CPU for comparison.

CUDA traces the rays via OptiX and accumulates the sample batches on the GPU. Each completed image is copied to host memory for OpenCV calibration, conversion and optional denoising. Training-device selection is independent. To measure end-to-end benefit on a training host, repeat the capture with `renderer.backend=mitsuba_llvm` and a different output directory, keeping pose, image size, light rigs and sample count fixed. Compare the per-rig front/wrist pair times in the two state files after warm-up. These times include image processing and writes. Metal and LLVM have both rendered the full gallery on the project Mac; CUDA throughput and training throughput require measurements on NVIDIA hardware. [Mitsuba variant documentation](https://mitsuba.readthedocs.io/en/stable/src/key_topics/variants.html)
