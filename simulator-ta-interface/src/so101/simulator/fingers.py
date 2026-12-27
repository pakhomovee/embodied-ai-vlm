"""Experimental, simulator-only finger surface and passive jaw flex models."""

import numpy as np
import sapien

# Planes in link coordinates. These separate the raised tip from the
# recessed gripping lands on the two supplied SO-101 meshes.
MODELS = ("baseline", "geometry", "flex", "both", "patch")
FIXED_CUTS = (-.0935, -.0835, -.0635, -.039)
MOVING_CUTS = (-.0715, -.0615, -.027)
FLEX_JOINT = "passive_jaw_flex"


def clipped_sections(points, triangles, axis, cuts):
    """Vertex sets for convex pieces with a shared edge ring at every cut."""
    cuts = np.asarray(cuts, dtype=float)
    if not np.all(np.diff(cuts) > 0):
        raise ValueError("Section planes must be strictly increasing")
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    a, b = points[edges[:, 0]], points[edges[:, 1]]
    previous = points[:0]
    lower = -np.inf
    for upper in (*cuts, np.inf):
        interior = points[(points[:, axis] >= lower) & (points[:, axis] <= upper)]
        crossing = (np.minimum(a[:, axis], b[:, axis]) < upper) & (
            np.maximum(a[:, axis], b[:, axis]) > upper)
        start = a[crossing]
        vector = b[crossing] - start
        t = (upper - start[:, axis]) / vector[:, axis]
        ring = start + t[:, None] * vector
        yield np.vstack((previous, interior, ring))
        previous, lower = ring, upper


def add_flex_link(builder, carrier):
    """Put the moving mesh on a short passive slide along its local opening axis.

    Preserve total moving mass and inertia at zero displacement. This is a
    lumped approximation of jaw flex, not a measured material property.
    """
    jaw = builder.create_link_builder(carrier)
    jaw.set_name(carrier.name)
    carrier.set_name("moving_jaw_carrier")
    jaw.set_joint_name(FLEX_JOINT)
    jaw.set_joint_properties("prismatic", [[0., .001]], sapien.Pose(), sapien.Pose())
    jaw.visual_records, carrier.visual_records = carrier.visual_records, []
    jaw.collision_groups = list(carrier.collision_groups)
    # SAPIEN 3.0's builder stores the imported URDF inertial record here.
    mass, inertia, center = carrier._mass, carrier._inertia, carrier._cmass_local_pose
    if carrier._auto_inertial or mass <= 0:
        raise ValueError("Expected an explicit URDF jaw inertia")
    carrier.set_mass_and_inertia(.1 * mass, center, .1 * inertia)
    jaw.set_mass_and_inertia(.9 * mass, center, .9 * inertia)
    return jaw


def configure(env, variant):
    """Select a diagnostic before reset. Leave all encoder targets unchanged."""
    if variant not in MODELS:
        raise ValueError(variant)
    if variant == "baseline":
        return
    from omegaconf import open_dict

    if variant == "patch":
        # Only the left follower handles green in Sort. Preserve the reference
        # right arm, including the single-arm Lift and Stack tasks.
        if "left" in env.arms:
            calibration = env.station.arm.ta.left
            with open_dict(calibration):
                calibration.fixed_tip_patch = True
        return
    for side in env.arms:
        calibration = env.station.arm.ta[side]
        with open_dict(calibration):
            calibration.clip_fingers = variant != "flex"
            calibration.flex_stiffness = 0 if variant == "geometry" else 12000
