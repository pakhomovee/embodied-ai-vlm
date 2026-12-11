# Block catalogue

## Printed collection

![Rendered letter faces on the left and matching reverse faces on the right](figures/symbol-collection.png)

The two panels show the same 26 actors in Figure 3 order, flipped between captures. The masks come from the native course catalogue image. Each two-tile texture contains the reverse symbol and the corresponding uppercase letter. The visual mesh maps them onto opposite ends, leaving the sides in the configured paint color. The masks retain the separate dots, equals strokes and underlines on 6 and 9.

M/+, N/−, Q/× and R/÷ have circular end faces. The other 22 entries have square faces. We model the printed pieces with the course’s nominal 3 cm cube or cylinder dimensions. Individual depths are not specified for every printed piece. The seven further unmarked reference shapes keep their own illustrated measurements. Both appearance profiles share the full collection.

The existing task IDs `natural_cube`, `red_cube`, `green_cube` and `cylinder` select A/0, B/1, C/2 and M/+ respectively. Other entries use `block_<lowercase letter>`, for example `block_r` for R/÷. See the [object catalogue](../../configs/objects/course.yaml).

![Orthographic views of the arch](figures/block.svg)

The supplied screenshot reproduces Figure 3 of the real-world handout. Its labels give **approximate outer dimensions**, in centimetres, with each piece oriented as pictured. The front faces show uppercase letters and the reverse faces show digits or mathematical symbols. Solid red and green materials suffice for the first benchmark scenes.

| Shape | Footprint (cm) | Height (cm) |
|---|---:|---:|
| Cube | 3 × 3 | 3 |
| Thin blue rectangular block, upright | 3 × 1.5 | 6 |
| Red rectangular block, upright | 3 × 3 | 6 |
| Orange cylinder | 3 diameter | 3 |
| Orange curved wedge | 3 × 3 | 3 |
| Wooden arch | 6 × 3 | 3 |
| Teal half-cylinder | 3.4 × 3 | 1.7 |
| Small yellow triangular prism | 4.1 × 3 | 2 |
| Large orange triangular prism | 6 × 3 | 2.8 |

All three benchmarks use the **3 cm cube**. The other shapes are references for a possible custom task. The image leaves the arch opening and the curved wedge's exact profile unspecified.

The [block builders](../../src/so101/simulator/objects.py) use dynamic rigid bodies and matching collision geometry. The arch opening is modeled as a semicircle of radius 1.5 cm and the curved wedge as a quarter circle. These are estimates from Figure 3. The gallery uses solid colors. The 32 mm wrist board footprint is supported by the bundled mount and the [mount guide](https://github.com/TheRobotStudio/SO-ARM100/tree/main/Optional/Wrist_Cam_Mount_32x32_UVC_Module).

Each entry in the [object catalogue](../../configs/objects/course.yaml) uses the same four fields. Replace `<id>` with the catalogue key, for example `red_cube` or `wooden_arch`.

| Hydra key | Meaning |
|---|---|
| `setup.objects.catalog.<id>.name` | Display label and SAPIEN entity name. |
| `setup.objects.catalog.<id>.shape` | Geometry builder used for collision and rendering. Supported profiles are box, cylinder, triangle, half, quarter and arch. |
| `setup.objects.catalog.<id>.size_cm` | Full width along x, extrusion depth along y and height above the base along z. For a cylinder, width sets its diameter and depth should match it. |
| `setup.objects.catalog.<id>.symbols` | Front letter and reverse symbol in catalogue order. Omitted on the unmarked geometric samples. |
| `setup.objects.catalog.<id>.face_mask` | Optional grayscale ink coverage, relative to the repository root. White selects the printed marking and black selects the base paint. |
| `setup.objects.catalog.<id>.visual_mesh` | Unit box or cylinder mesh supplying texture coordinates for opposite faces. Scaled to the configured dimensions. |
| `setup.objects.catalog.<id>.color` | Solid red, green and blue material channels in the unit interval. |


| Hydra key | Meaning |
|---|---|
| `setup.objects.curve_samples` | Number of angular sample points including endpoints on the half and quarter profiles. |
| `setup.objects.arch_samples` | Number of sample points along the semicircular opening. Each adjacent pair bounds a convex slice. |
| `setup.objects.arch_radius_fraction` | Opening radius divided by overall block width, estimated from the pictured arch. |
| `setup.objects.static_friction` | Static friction coefficient for custom convex profiles. |
| `setup.objects.dynamic_friction` | Sliding friction coefficient for custom convex profiles. |
| `setup.objects.restitution` | Normal restitution coefficient for convex profile contacts. |
| `setup.objects.primitive_static_friction` | Static friction coefficient for box and cylinder primitives. |
| `setup.objects.primitive_dynamic_friction` | Sliding friction coefficient for box and cylinder primitives. |
| `setup.objects.primitive_restitution` | Restitution coefficient for box and cylinder primitives. |

### Natural wood finishes

In the photorealistic preset, `setup.objects.wood` maps finish names to RGB texture files. Each natural object's `setup.objects.catalog.<key>.wood_finish` selects its swatch. The defaults are `fine_grain` for the A/0 cube, `end_grain` for the H/7 cube, and `long_grain` for the arch. These names describe the visible patterns. The wood species and coating are unknown.

The default finishes use three crops of the photographed diffuse map from [Poly Haven’s Wood Table 001](https://polyhaven.com/a/wood_table_001) (CC0, photography by Dimitrios Savva and processing by Rico Cilliers). Each crop is rotated across the face and its log-luminance variation is remapped around the mean color of the corresponding course swatch. This gives the portraits visibly distinct grain at catalogue resolution. The grain and its scale are appearance estimates.

The softer original textures remain available as `course_fine_grain`, `course_end_grain`, and `course_long_grain`. These come from the top, left end, and long front strip of the arch in Figure 3 of the [course handout](../../guidance/track1_details/track1_realworld_details.pdf). On the cubes, white ink is composited over the grain only on the two printed faces. On the arch, the texture coordinates span the entire object so the grain continues across the collision hulls. The finish changes appearance only. Training can vary these choices between runs; a robustness claim would require evaluation on held-out real blocks.
