"""Low-fidelity SO-101 blocks and tabletop markings. Scene coordinates are metres."""

from dataclasses import dataclass

import numpy as np
import sapien
from sapien import physx, render

from .setup import default_station


@dataclass(frozen=True)
class Block:
    name: str
    shape: str
    size_cm: tuple[float, float, float]
    color: tuple[float, float, float]


def block_catalog(settings):
    return {key: Block(item.name, item.shape, tuple(item.size_cm), tuple(item.color))
            for key, item in settings.catalog.items()}


def __getattr__(name):
    # Preserve the original read-only default catalogue for external callers.
    if name == "BLOCKS":
        return tuple(block_catalog(default_station().objects).values())
    raise AttributeError(name)


def _profiles(shape, width, height, settings):
    """Convex cross-sections in the x-z plane, in centimetres."""
    if shape == "triangle":
        return [[(-width / 2, 0), (width / 2, 0), (0, height)]]
    if shape in ("half", "quarter"):
        half = shape == "half"
        angles = np.linspace(0, np.pi if half else np.pi / 2, settings.curve_samples)
        radius = width / 2 if half else width
        offset = 0 if half else -width / 2
        arc = [(offset + radius * np.cos(a), height * np.sin(a)) for a in angles]
        return [arc if half else [(offset, 0), *arc]]
    if shape != "arch":
        raise ValueError(f"Unknown profile: {shape}")

    # The opening is estimated from Figure 3. Separate hulls keep it traversable.
    radius = width * settings.arch_radius_fraction
    angles = np.linspace(np.pi, 0, settings.arch_samples)
    bottom = [(-width / 2, 0), *((radius * np.cos(a), radius * np.sin(a)) for a in angles),
              (width / 2, 0)]
    return [[left, right, (right[0], height), (left[0], height)]
            for left, right in zip(bottom, bottom[1:])]


def build_block(scene, block, xy=(0, 0), settings=None):
    """Create a dynamic block at rest height, with its local origin at the base."""
    if settings is None:
        settings = default_station().objects
    width, depth, height = block.size_cm
    builder = scene.create_actor_builder()
    if block.shape in ("box", "cylinder"):
        contact = scene.create_physical_material(settings.primitive_static_friction,
                                                 settings.primitive_dynamic_friction,
                                                 settings.primitive_restitution)
    builder.initial_pose = sapien.Pose([*xy, 0])
    center = sapien.Pose([0, 0, height / 200])
    if block.shape == "box":
        half_size = np.asarray(block.size_cm) / 200
        builder.add_box_visual(center, half_size, block.color)
        builder.add_box_collision(center, half_size, material=contact)
        return builder.build(name=block.name)
    if block.shape == "cylinder":
        upright = sapien.Pose(center.p, [2**-0.5, 0, 2**-0.5, 0])
        builder.add_cylinder_visual(upright, width / 200, height / 200, block.color)
        builder.add_cylinder_collision(upright, width / 200, height / 200, material=contact)
        return builder.build(name=block.name)

    entity = sapien.Entity()
    entity.name = block.name
    entity.pose = builder.initial_pose
    rigid = physx.PhysxRigidDynamicComponent()
    body = render.RenderBodyComponent()
    material = render.RenderMaterial(base_color=[*block.color, 1])
    contact = scene.create_physical_material(settings.static_friction, settings.dynamic_friction,
                                             settings.restitution)
    for profile in _profiles(block.shape, width, height, settings):
        vertices = [[x, y, z] for y in (-depth / 2, depth / 2) for x, z in profile]
        hull = physx.PhysxCollisionShapeConvexMesh(vertices, [0.01] * 3, contact)
        rigid.attach(hull)
        # Reuse the cooked collision surface for rendering, with flat face normals.
        faces = hull.vertices[hull.triangles] * 0.01
        normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        points = faces.reshape(-1, 3)
        body.attach(render.RenderShapeTriangleMesh(
            points, np.arange(len(points)).reshape(-1, 3), np.repeat(normals, 3, axis=0),
            np.zeros((len(points), 2)), material,
        ))
    entity.add_component(rigid)
    entity.add_component(body)
    scene.add_entity(entity)
    return entity


def build_tape(scene, layout=None):
    """Figure 2 markings. +x points across the table away from the followers."""
    if layout is None:
        layout = default_station().layout
    builder = scene.create_actor_builder()
    width = layout.tape_width_m
    near = layout.near_boundary_m
    far = near + width + layout.clear_depth_m
    rails = layout.rail_centers
    for i, y in enumerate(rails):
        start = near if i in (0, len(rails) - 1) else 0
        end = far + width
        builder.add_box_visual(sapien.Pose([(start + end) / 2, y, layout.tape_center_z_m]),
                               [(end - start) / 2, width / 2, layout.tape_thickness_m / 2], layout.tape_rgb)
    for x in (near + width / 2, far + width / 2):
        builder.add_box_visual(sapien.Pose([x, (rails[0] + rails[-1]) / 2, layout.crossbar_center_z_m]),
                               [width / 2, (rails[-1] - rails[0] + width) / 2, layout.tape_thickness_m / 2], layout.tape_rgb)
    half_depth = layout.table_depth_m / 2
    builder.add_box_visual(sapien.Pose([half_depth, -width / 2, layout.tape_center_z_m]),
                           [half_depth, width / 2, layout.tape_thickness_m / 2], layout.tape_rgb)
    return builder.build_static(name="Boundary tape")
