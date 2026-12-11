# Lift

[Inspect the reconstructed Lift scene interactively](../interactive-review.md) at reset, approach, or verified two-jaw contact.

The gallery and Lift both compose the Hydra group [setup/track1.yaml](../../../configs/setup/track1.yaml). It holds Figure 2 measurements in metres, native camera intrinsics in pixels, and the five distortion coefficients in course order. The table, arm mounts, tape and Lift spawn region are derived from these inputs. The independent geometry test checks the built scene against the handout. To override a value for one run, use Hydra syntax, e.g. `uv run --locked python scripts/render_lift.py seed=3 setup.cameras.wrist_fovy_deg=55 output=runs/lift/wide-wrist`. Omit the FOV override for the calibrated view.

Run `uv run --locked python scripts/render_lift.py --seed 3` after the [renderer setup](../../../README.md#simulation-smoke-test). The two 640 × 480 PNGs in `runs/lift/` show the same physics state. Seed 3 is a demonstration placement visible from the right wrist.

The [Lift scene](../../../src/so101/simulator/lift.py) uses a finite 120 × 60 cm tabletop. Its top is at z=0. Table thickness is modeled as 2 cm. The two base footprints are centered 11.9 and 48.1 cm from the diagram's left edge. The SO-101 base shell is 11.0925 cm wide, about 0.93 mm wider than the diagram's nominal 11.0 cm. We preserve the mesh scale, align its rear edge to the near table edge, and use the mesh underside to set mounting height. Exact base reference points in the lab are unspecified. The right follower uses the console Lift starting angles, and the parked left follower uses its documented Sort starting angles. Gripper opening is mapped linearly over the URDF joint range. The red cube is axis-aligned at spawn and its footprint fits within the right zone.

The [Lift run configuration](../../../configs/render_lift.yaml) controls the initial scene and capture. The wrist observation comes from the active right follower.

| Hydra key | Meaning |
|---|---|
| `seed` | Seed passed to NumPy’s generator when sampling the target center uniformly inside the clear right-hand zone, inset by half its footprint. |
| `block` | Catalogue ID of the target. The course Lift task uses red_cube. |
| `arm_settle_steps` | Physics steps taken after setting both follower drive targets and before spawning the target. |
| `cube_settle_steps` | Additional physics steps the render command takes after spawn and before capturing both cameras. |
| `output` | Directory receiving front.png and wrist.png. |
