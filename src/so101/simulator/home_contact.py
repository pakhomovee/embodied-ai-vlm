"""Small, rounded wooden blocks for the Home Copy setup."""

from itertools import product

import numpy as np
import sapien


def rounded_vertices(half_mm, radius_mm):
    """Approximate the sum of an inset cube and a ball at 56 support points.

    Include normals of all six faces, twelve edges and eight corners. Keep
    the faces planar, symmetric and at the full outside dimension, including
    when a tower of blocks is resting on the table.
    """
    if not 0 < radius_mm < half_mm:
        raise ValueError("Rounding must be smaller than the block half width")
    normals = np.array(list(product((0, 1), repeat=3))[1:], float)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    octant = half_mm - radius_mm + radius_mm * normals
    signs = np.array(list(product((-1, 1), repeat=3)))
    return np.unique((octant[:, None] * signs).reshape(-1, 3), axis=0)


def rounded_block(scene, name, pose, material, density, half_mm, radius_mm):
    """Cook in mm for the convex hull tolerance, then scale to meters."""
    points = rounded_vertices(half_mm, radius_mm)
    shape = sapien.physx.PhysxCollisionShapeConvexMesh(points, [0.001] * 3, material)
    shape.set_collision_groups([1, 1, 0, 0])
    shape.density = density
    body = sapien.physx.PhysxRigidDynamicComponent()
    body.attach(shape)
    cube = sapien.Entity()
    cube.name = name
    cube.add_component(body)
    cube.pose = pose
    scene.add_entity(cube)
    return cube
