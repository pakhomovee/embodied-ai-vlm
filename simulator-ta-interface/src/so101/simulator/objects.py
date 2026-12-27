"""Low-fidelity SO-101 blocks and tabletop markings. Scene coordinates are metres."""

from dataclasses import dataclass

from pathlib import Path

import cv2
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
    face_mask: str | None = None
    visual_mesh: str | None = None
    symbols: tuple[str, ...] = ()
    wood_finish: str | None = None
    tint_grain: bool = False
    face_texture: str | None = None


def block_catalog(settings):
    return {key: Block(item.name, item.shape, tuple(item.size_cm), tuple(item.color),
                       item.get("face_mask"), item.get("visual_mesh"), tuple(item.get("symbols", ())),
                       item.get("wood_finish"), face_texture=item.get("face_texture"))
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


def _wood_rgb(block, settings):
    root = Path(__file__).resolve().parents[3]
    path = root / settings.wood[block.wood_finish]
    swatch = cv2.imread(str(path))
    if swatch is None:
        raise ValueError(f"Cannot read wood texture {path}")
    srgb = swatch[:, :, ::-1].astype(np.float32) / 255
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def _texture(rgb):
    rgba = np.dstack((rgb, np.ones(rgb.shape[:2])))
    return render.RenderTexture2D(np.rint(255 * rgba).astype(np.uint8),
                                  "R8G8B8A8Unorm", address_mode="edge")


def build_block(scene, block, xy=(0, 0), settings=None, *, pose=None, visual_rotation=None):
    """Create a dynamic block at rest height, with its local origin at the base."""
    if settings is None:
        settings = default_station().objects
    width, depth, height = block.size_cm
    builder = scene.create_actor_builder()
    if block.shape in ("box", "cylinder"):
        contact = scene.create_physical_material(settings.primitive_static_friction,
                                                 settings.primitive_dynamic_friction,
                                                 settings.primitive_restitution)
    builder.initial_pose = sapien.Pose([*xy, 0]) if pose is None else pose
    center = sapien.Pose([0, 0, height / 200])
    if block.shape in ("box", "cylinder"):
        half_size = np.asarray(block.size_cm) / 200
        upright = sapien.Pose(center.p, [2**-0.5, 0, 2**-0.5, 0])
        if block.face_texture:
            root = Path(__file__).resolve().parents[3]
            material = render.RenderMaterial(roughness=0.46)
            material.base_color_texture = render.RenderTexture2D(str(root / block.face_texture))
            visual = center if visual_rotation is None else sapien.Pose(center.p, visual_rotation)
            builder.add_visual_from_file(str(root / block.visual_mesh), visual, 2 * half_size, material)
        elif block.face_mask:
            root = Path(__file__).resolve().parents[3]
            mask = cv2.imread(str(root / block.face_mask), cv2.IMREAD_GRAYSCALE)
            if mask is None or not block.visual_mesh:
                raise ValueError(f"Missing face mask or visual mesh for {block.name}")
            ink = mask[:, :, None].astype(float) / 255
            background = np.asarray(block.color)
            if block.wood_finish:
                side = mask.shape[0]
                grain = cv2.resize(_wood_rgb(block, settings), (side, side))
                if block.tint_grain:
                    luminance = grain.mean(axis=2, keepdims=True)
                    grain = np.clip(background * (luminance / luminance.mean()), 0, 1)
                background = np.concatenate((grain, grain[::-1], grain.transpose(1, 0, 2)), axis=1)
                ink = np.pad(ink, ((0, 0), (0, side), (0, 0)))
            rgb = (1 - ink) * background + ink
            material = render.RenderMaterial()
            material.base_color_texture = _texture(rgb)
            visual = center if visual_rotation is None else sapien.Pose(center.p, visual_rotation)
            builder.add_visual_from_file(str(root / block.visual_mesh), visual,
                                         2 * half_size, material)
        elif block.shape == "box":
            builder.add_box_visual(center, half_size, block.color)
        else:
            builder.add_cylinder_visual(upright, width / 200, height / 200, block.color)
        if block.shape == "box":
            builder.add_box_collision(center, half_size, material=contact)
        else:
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
    if block.wood_finish:
        material = render.RenderMaterial()
        material.base_color_texture = _texture(_wood_rgb(block, settings))
    for profile in _profiles(block.shape, width, height, settings):
        vertices = [[x, y, z] for y in (-depth / 2, depth / 2) for x, z in profile]
        hull = physx.PhysxCollisionShapeConvexMesh(vertices, [0.01] * 3, contact)
        rigid.attach(hull)
        # Reuse the cooked collision surface for rendering, with flat face normals.
        faces = hull.vertices[hull.triangles] * 0.01
        normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        points = faces.reshape(-1, 3)
        uv = np.zeros((len(points), 2))
        if block.wood_finish:
            # Project in whole-block coordinates so the arch grain crosses hull boundaries.
            unit = points / (np.asarray(block.size_cm) / 100) + [0.5, 0.5, 0]
            axis = np.repeat(np.argmax(np.abs(normals), axis=1), 3)
            uv[:, 0] = np.where(axis == 0, unit[:, 1], unit[:, 0])
            uv[:, 1] = np.where(axis == 2, unit[:, 1], unit[:, 2])
        body.attach(render.RenderShapeTriangleMesh(
            points, np.arange(len(points)).reshape(-1, 3), np.repeat(normals, 3, axis=0),
            uv, material,
        ))
    entity.add_component(rigid)
    entity.add_component(body)
    scene.add_entity(entity)
    return entity


def build_tape(scene, layout=None, *, measured=False):
    """Figure 2 markings. +x points across the table away from the followers."""
    if layout is None:
        layout = default_station().layout
    builder = scene.create_actor_builder()
    if layout.table_asset:
        path = Path(__file__).resolve().parents[3] / layout.table_asset
        material = render.RenderMaterial(roughness=0.55)
        material.base_color_texture = render.RenderTexture2D(str(path.with_suffix(".png")), srgb=False)
        if measured:
            path = path.parent.parent / "table-visual.obj"
        builder.add_visual_from_file(str(path), material=material)
        return builder.build_static(name="Boundary tape")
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
