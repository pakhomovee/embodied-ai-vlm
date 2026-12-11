# Station geometry

![Station plan and tabletop section](figures/station.svg)

![Follower root and base datums](figures/arm-mount.svg)

Figure 2 of the [real-world handout](../../guidance/track1_details/track1_realworld_details.pdf) gives approximate, manually measured dimensions. Read left and right from the diagram with the arm bases along the near edge.

- The working section is 60 cm wide and the tabletop is 60 cm deep. The diagram shows another 58.2 cm of table beyond the 1.8 cm divider.
- The black tape is 1.8 cm wide. The three adjacent zones have clear widths of 16.6, 15.6, and 16.6 cm from left to right, each with a clear depth of 16.4 cm. The near edge of the taped zone boundary is 15 cm from the near table edge.
- The front camera's optical center projects onto the table 31.6 cm from the left edge and 26 cm from the near edge. Its height is 40.7 cm. The SAPIEN example places it at `(0.260, 0.316, 0.407)` m in its own coordinate frame.
- For the low-fidelity scene, use Figure 2 for the finite strip lengths and arm placements. Flat visual strips over a continuous collision surface will let cubes slide across the tape. The front-camera example uses long box colliders to illustrate the markings.

The world origin is on the near table edge at the working face of the divider. Positive x runs away from the followers, positive y runs toward the left edge in Figure 2, and positive z runs upward. The right-hand zone borders the divider. See the [station configuration](../../configs/setup/track1.yaml).

| Hydra key | Meaning |
|---|---|
| `setup.layout.table_depth_m` | Near edge to far edge, along x. |
| `setup.layout.working_width_m` | Working face of the divider to the opposite outer edge, along +y. |
| `setup.layout.beyond_divider_m` | Clear table width beyond the opposite face of the divider. |
| `setup.layout.table_thickness_m` | Modeled thickness below the top-surface datum. |
| `setup.layout.tape_width_m` | Full strip width perpendicular to its length. Also sets divider width. |
| `setup.layout.near_boundary_m` | Near table edge to the near face of the first crossbar. |
| `setup.layout.clear_depth_m` | Open distance between the facing edges of the two crossbars. |
| `setup.layout.clear_widths_right_to_left_m` | Three open rail-to-rail distances, starting on the divider side. |
| `setup.layout.mount_edge_margin_m` | Gap from the nearest working-section edge to the nominal outside face of each arm footprint. |
| `setup.layout.mount_width_m` | Nominal lateral footprint width used to place each root on its footprint centerline. |
| `setup.layout.root_forward_m` | Distance along +x from the near edge to the URDF root, after aligning the rear shell face. |
| `setup.layout.root_height_m` | Height of the URDF root above the top surface with the shell underside resting on it. |
| `setup.layout.table_rgb` | Tabletop visual material, RGB channels in the unit interval. |
| `setup.layout.tape_rgb` | Visual material shared by the rails, crossbars and divider, in RGB order. |
| `setup.layout.tape_center_z_m` | Height of rail and divider centers above the tabletop. |
| `setup.layout.crossbar_center_z_m` | Height of crossbar centers at intersections, to avoid coincident faces. |
| `setup.layout.tape_thickness_m` | Full vertical thickness of the visual strips. The tabletop supplies the contact surface. |
