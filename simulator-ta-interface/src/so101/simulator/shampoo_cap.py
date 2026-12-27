"""Upright shampoo cap for a separate, single-object Lift transfer test."""
from dataclasses import dataclass

import numpy as np
import sapien
from sapien import physx, render


def cap_vertices(size_mm):
    """Convex outer envelope in mm. Slightly pointed ends and a rounded top rim."""
    size = np.asarray(size_mm, dtype=float)
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Expected positive cap length, width and height in mm")
    theta = np.arange(32) * (2 * np.pi / 32)
    x = np.cos(theta)
    y = np.sin(theta) * (1 - .16 * x**2)
    rings = [(0.96, -1), (1, -.87), (1, .77), (.97, .94), (.88, 1)]
    return np.vstack([np.column_stack((r*x, r*y, np.full_like(x, z))) for r, z in rings]) * size / 2


@dataclass
class Cap:
    body: physx.PhysxRigidDynamicComponent
    shape: physx.PhysxCollisionShapeConvexMesh
    vertices: np.ndarray

    @property
    def pose(self):
        return self.body.entity.pose * self.shape.local_pose

    def bounds(self):
        # Clearance must follow the actual rounded hull, including when tilted.
        pose = self.pose.to_transformation_matrix()
        world = self.vertices @ pose[:3, :3].T + pose[:3, 3]
        return world.min(0), world.max(0)


def build_cap(scene, cfg, pose, color):
    if (cfg.name != "shampoo_cap" or not np.isfinite([cfg.mass_g, cfg.static_friction,
            cfg.dynamic_friction, cfg.restitution, cfg.roughness]).all() or cfg.mass_g <= 0
            or not 0 <= cfg.dynamic_friction <= cfg.static_friction or not 0 <= cfg.restitution <= 1
            or not 0 <= cfg.roughness <= 1 or len(color) != 3 or not all(0 <= c <= 1 for c in color)):
        raise ValueError("Invalid shampoo cap material or mass")
    contact = scene.create_physical_material(cfg.static_friction, cfg.dynamic_friction, cfg.restitution)
    # Cook at millimetre scale to keep the small rim features. Use the resulting
    # hull for contact, inertial properties, rendering and height measurements.
    shape = physx.PhysxCollisionShapeConvexMesh(cap_vertices(cfg.size_mm), [.001] * 3, contact)
    shape.local_pose = sapien.Pose([0, 0, cfg.size_mm[2] / 2000])
    vertices = shape.vertices * .001
    triangles = shape.triangles
    faces = vertices[triangles]
    volume = np.abs(np.linalg.det(faces)).sum() / 6  # interior origin
    shape.density = float(cfg.mass_g * .001 / volume)
    body = physx.PhysxRigidDynamicComponent()
    body.attach(shape)

    normals = np.zeros_like(vertices)
    face_normals = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    face_normals /= np.linalg.norm(face_normals, axis=1, keepdims=True)
    for column in triangles.T:
        np.add.at(normals, column, face_normals)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    material = render.RenderMaterial(base_color=[*color, 1], specular=.55, roughness=cfg.roughness)
    mesh = render.RenderShapeTriangleMesh(vertices, triangles, normals, np.zeros((len(vertices), 2)), material)
    mesh.local_pose = shape.local_pose
    visual = render.RenderBodyComponent()
    visual.attach(mesh)
    entity = sapien.Entity()
    entity.name = cfg.name
    entity.pose = pose
    entity.add_component(body)
    entity.add_component(visual)
    scene.add_entity(entity)
    return Cap(body, shape, vertices)


def cap_pose(rng, zone, cfg):
    yaw = rng.uniform(-np.pi, np.pi) if cfg.yaw_deg is None else np.deg2rad(cfg.yaw_deg)
    if not np.isfinite(yaw):
        raise ValueError("Cap yaw must be finite")
    rotation = sapien.Pose(q=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    corners = cap_vertices(cfg.size_mm) @ rotation.to_transformation_matrix()[:2, :3].T / 1000
    low, high = zone[0] - corners.min(0), zone[1] - corners.max(0)
    if (low > high).any():
        raise ValueError("Cap does not fit inside the right zone")
    xy = rng.uniform(low, high) if cfg.xy_m is None else np.asarray(cfg.xy_m, dtype=float)
    if xy.shape != (2,) or not np.all((low <= xy) & (xy <= high)):
        raise ValueError("Entire cap footprint must fit inside the right zone")
    return sapien.Pose([*xy, 0], rotation.q), float(yaw)
