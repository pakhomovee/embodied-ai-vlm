# Archived drawing options

The active wiki uses [orthographic blueprints](../../simulation/cameras.md). These samples record the original design comparison.

The crosshair marks the optical center. The near edge is the edge beside the followers. All dimension labels are keys in the [station configuration](../../../configs/setup/track1.yaml). Hatching marks the tabletop section or the follower mounting footprints, depending on the projection.

## Orthographic projection

![Orthographic projection](orthographic.svg)

## Axonometric projection

![Axonometric projection](axonometric.svg)

## Paired elevations

![Paired elevations](paired-elevations.svg)

## Oblique projection

![Oblique projection](oblique.svg)

## Parameter descriptions

- `setup.cameras.front_from_left_m` — Left edge of the working area to the lens centerline, measured across the tabletop.
- `setup.cameras.front_from_near_m` — Follower-side table edge to the lens centerline, measured toward the far edge.
- `setup.cameras.front_height_m` — Top surface of the table to the optical center of the lens, measured vertically.
