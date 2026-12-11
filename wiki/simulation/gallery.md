# Gallery rendering

## Render modes and files

One entry point, `scripts/gallery.py`, keeps the asset order, poses, camera framing, and contact-sheet layout consistent. The two presets write separate files. The published high-fidelity sheet is a JPEG in the wiki; a default local render writes a PNG under `runs/`.

| Mode | Command from repository root | Default local output | Published gallery |
|---|---|---|---|
| Fast raster | `uv run --locked python scripts/gallery.py` | `runs/gallery.png` | [Low fidelity](figures/gallery.png) |
| High-fidelity path tracing | `uv run --locked --extra raytrace python scripts/gallery.py --raytraced` | `runs/gallery-raytraced.png` | [High fidelity](figures/gallery-raytraced.jpg) |

On the project Mac, set the environment variables in the [renderer setup](reconstruction.md#reproduce) first. Use `--output PATH` to choose another destination. The [wood detail](figures/gallery-wood.jpg) is a crop of the high-fidelity gallery.

## Which device renders the images?

SAPIEN rasterizes the fast gallery on the Apple M4 GPU through Vulkan, translated to Metal by MoltenVK. The high-fidelity gallery, collection, Lift reconstruction and review use the shared Mitsuba backend selector. The default `renderer.backend=auto` tries NVIDIA CUDA/OptiX, Apple Metal, then LLVM CPU. Each candidate must have an installed RGB variant, an available Dr.Jit device, and a working test ray intersection. The startup log reports the chosen variant. On the project M4 an automatic gallery render selected `metal_ad_rgb`. Request `renderer.backend=mitsuba_cuda` to require GPU tracing on a training host. See [CUDA setup and verification](reconstruction.md#cuda-rendering). The earlier native SAPIEN ray-tracing attempt reported an unsupported device on this M4/MoltenVK setup. [Reconstruction notes](reconstruction.md)

| Hydra setting | Startup variant | Use |
|---|---|---|
| `auto` (default) | First working variant in the order above | Portable gallery, collection, Lift capture and review commands |
| `mitsuba_cuda` | `cuda_ad_rgb` | Require NVIDIA acceleration for a training-data run |
| `mitsuba_metal` | `metal_ad_rgb` | Require Apple GPU acceleration |
| `mitsuba_llvm` | `llvm_ad_rgb` | Reproduce CPU references or benchmark a GPU against the CPU |

An explicit override requires that backend to pass the probe. For offline Lift captures, `state.json` records the effective variant even when the requested setting was `auto`. CUDA and Metal accumulate sample batches on the GPU before transferring each finished image to OpenCV. The PyTorch device picker controls model computation independently. [Shared renderer preset](../../configs/renderer/path_traced.yaml) · [Backend selector](../../src/so101/simulator/ray_backend.py)

**Verification on the project M4.** Automatic selection chose `metal_ad_rgb` for the full gallery at 128 samples per pixel and chose `llvm_ad_rgb` with GPU access disabled. The Metal and LLVM sheets were both 1200 × 4130 pixels. Their mean absolute difference over the entire sheet, including captions and margins, was 0.00017 on the 0–255 channel scale. CUDA rendering and throughput still need verification on an NVIDIA host.

## Gallery layout

The gallery viewer shows the complete asset catalogue in SAPIEN. For the fitted Lift cameras and path-traced lighting, use the [interactive reconstruction viewer](interactive-review.md).

The [gallery config](../../configs/gallery.yaml) controls the catalogue camera, portrait staging and exported contact sheet. The front and wrist observation cameras still use their shared [station calibration](cameras.md). Offsets are vectors from the subject to the catalogue camera.

Run `uv run --locked python scripts/render_collection.py` for a two-panel sheet of every printed face. The command renders the blocks, flips each actor, and writes `runs/collection.png`. The [collection preset](../../configs/render_collection.yaml) sets `columns` (pieces per row), `spacing_m` (center-to-center distance), `panel_px` (single-panel width and height), `fovy_deg` (camera vertical field of view) and `output` (image path). The [rendered collection](figures/symbol-collection.png) follows Figure 3’s row order.

| Hydra key | Meaning |
|---|---|
| `view` | Open the interactive SAPIEN viewer after taking the portraits. |
| `output` | Image file written for the assembled contact sheet. |


| Hydra key | Meaning |
|---|---|
| `studio.floor_rgba` | Red, green, blue and opacity of the backdrop outside the table. |
| `studio.floor_roughness` | Backdrop material roughness in the unit interval. |
| `studio.resolution_px` | Catalogue camera width and height in pixels. |
| `studio.fovy_deg` | Catalogue camera’s full vertical field of view. |
| `studio.clip_m` | Near and far depth clipping distances for portraits. |
| `studio.tape_target_m` | World point the strip-layout portrait is aimed at. |
| `studio.tape_offset_m` | World-space camera offset from the tape target. |
| `studio.arm_offset_m` | World-space camera offset from the center of the right arm’s collision bounds. |
| `studio.wrist_offset_m` | Offset from the optical center for the wrist housing portrait, expressed in wrist-local axes. |
| `studio.rig_target_m` | World point used to frame the overhead boom. |
| `studio.rig_offset_m` | World-space camera offset from the boom portrait target. |
| `studio.front_block` | Catalogue key for the block shown in the front observation tile. |
| `studio.front_block_xy_m` | World x and y of the block base in the front observation tile. |
| `studio.portrait_xy_m` | World x and y of each block base during its individual portrait. |
| `studio.portrait_target_z_m` | Height above the tabletop aimed at when taking block portraits. |
| `studio.portrait_offset_m` | Camera offset in world axes from the portrait target. Shared across all blocks. |
| `studio.grid_cols` | Number of blocks per row of the staged viewer layout. |
| `studio.grid_origin_m` | World x and y of the first staged block. |
| `studio.grid_spacing_m` | Increment in x per row and y per column of the staged layout. |
| `studio.viewer_xyz_m` | Interactive viewer’s starting world position. |
| `studio.viewer_rpy_rad` | Interactive viewer’s starting roll, pitch and yaw in radians. |


| Hydra key | Meaning |
|---|---|
| `sheet.tile_px` | Width and height allocated to each tile in pixels. |
| `sheet.columns` | Number of tiles across the exported sheet. |
| `sheet.header_px` | Height of the band above the first tile row. |
| `sheet.background_gray` | Sheet background intensity, from black to white on the eight-bit scale. |
| `sheet.inset_px` | Horizontal margin on either side of the image within a tile. |
| `sheet.image_height_px` | Maximum portrait height. Images retain their aspect ratio. |
| `sheet.title_xy_px` | Main title baseline origin in sheet pixels from top left. |
| `sheet.subtitle_xy_px` | Subtitle baseline origin in sheet pixels from top left. |
| `sheet.name_xy_px` | Block name baseline offset from the tile’s inset left edge and row top. |
| `sheet.detail_xy_px` | Detail baseline offset from the tile’s inset left edge and row top. |
| `sheet.title_scale` | OpenCV font scale for the main sheet title. |
| `sheet.subtitle_scale` | Font scale for the sheet subtitle. |
| `sheet.name_scale` | Font scale for entity names. |
| `sheet.detail_scale` | Font scale for the dimension or description line. |
| `sheet.heading_bgr` | Blue, green and red channel intensities for the main title and entity names. |
| `sheet.subtitle_bgr` | Blue, green and red channel intensities for the sheet subtitle. |
| `sheet.detail_bgr` | Blue, green and red channel intensities for tile details. |
| `sheet.heading_weight_px` | Stroke thickness in pixels for title and entity names. |
| `sheet.detail_weight_px` | Stroke thickness in pixels for subtitle and details. |

## Path-traced gallery

[Open the full-resolution path-traced contact sheet](figures/gallery-raytraced.jpg). It uses the same catalogue order, camera poses, calibrated front view, and sheet layout as the [raster gallery](figures/gallery.png). Each block portrait shows one orientation. The [two-sided print sheet](figures/symbol-collection.png) shows both faces.

From the ray-tracing environment described in [reconstruction](reconstruction.md), run

```sh
uv run --locked --extra raytrace python scripts/gallery.py --raytraced
```

The [gallery preset](../../configs/gallery_raytraced.yaml) selects the photorealistic appearance and the shared path tracer. `light_rig` selects a family in `renderer.rigs` (default `side`). The rig moves with the off-table portrait station so every specimen receives the same light. Override `setup.objects.catalog.natural_cube.wood_finish=end_grain` to photograph the same cube with another grain pattern.

Use `uv run --locked --extra raytrace python scripts/render_collection.py --raytraced` for the [path-traced two-sided print sheet](figures/collection-raytraced.png). The left panel shows the letters, including A and H on natural wood. The right panel shows the same pieces flipped over.
