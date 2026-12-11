# Block catalogue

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
