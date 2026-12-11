# Gallery rendering

The [gallery config](../../configs/gallery.yaml) controls the catalogue camera, portrait staging and exported contact sheet. The front and wrist observation cameras still use their shared [station calibration](cameras.md). Offsets are vectors from the subject to the catalogue camera.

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
