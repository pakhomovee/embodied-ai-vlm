"""Render-only fittings for the white SO-101 follower. Link coordinates in mm."""

from itertools import product

import numpy as np
import sapien

from .camera_hardware import box, cable, cylinder, finish, rounded_case


def _attach(entity, body):
    """Batch untextured fittings by finish to stay within the Vulkan descriptor pool."""
    groups = {}
    for shape in body.render_shapes:
        transform = shape.local_pose.to_transformation_matrix()
        rotation = transform[:3, :3]
        if isinstance(shape, sapien.render.RenderShapeBox):
            scale = shape.half_size
        elif isinstance(shape, sapien.render.RenderShapeCylinder):
            scale = np.array([shape.half_length, shape.radius, shape.radius])
        else:
            scale = shape.scale
        for part in shape.parts:
            material = part.material
            key = (*material.base_color, material.roughness, material.metallic)
            _, vertices, normals, faces = groups.setdefault(key, (material, [], [], []))
            faces.append(part.triangles + sum(map(len, vertices)))
            vertices.append((part.vertices * scale) @ rotation.T + transform[:3, 3])
            normal = (part.get_vertex_normal() / scale) @ rotation.T
            normals.append(normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12))
    component = sapien.render.RenderBodyComponent()
    for material, vertices, normals, faces in groups.values():
        points = np.vstack(vertices)
        component.attach(sapien.render.RenderShapeTriangleMesh(
            points, np.vstack(faces), np.vstack(normals), np.zeros((len(points), 2)), material
        ))
    entity.add_component(component)


def finish_follower(builder):
    """Separate the matte print, satin ABS housings and controller backing."""
    pla = finish([0.75, 0.735, 0.695], 0.69)
    abs_black = finish([0.027, 0.029, 0.034], 0.43)
    plate = finish([0.65, 0.63, 0.57], 0.57)
    for link in builder.link_builders:
        for visual in link.visual_records:
            if "sts3215" in visual.filename:
                visual.material = abs_black
            elif "waveshare" in visual.filename:
                visual.material = plate
            else:
                visual.material = pla


def _pivot(scene, entity, steel, recess, jaw):
    # The four counterbores are on a 14 mm pitch circle. The sleeve between
    # the 36.4 mm horn faces and the printed forks is visible edge-on.
    builder = scene.create_actor_builder()
    origin = sapien.Pose()
    for sign, seat in [(-1, -3.5), (1, 39.9)]:
        cylinder(builder, origin, [0, 0, seat - sign * 2], 9.1, 2.6, steel, (0, 0, 1))
        for x, y in product((-4.95, 4.95), repeat=2):
            z = seat + sign * (1.25 if jaw else 0.9)
            cylinder(builder, origin, [x, y, z], 2.25, 1.8, steel, (0, 0, 1))
            for length, width in [(2.8, 0.61), (0.61, 2.8)]:
                box(builder, origin, [x, y, z + sign * 0.9], [length, width, 0.1], recess)
    _attach(entity, builder.build_render_component())


def _base(scene, entity, steel, black, thickness):
    """Twin edge clamps and the rear-facing servo bus adapter."""
    builder = scene.create_actor_builder()
    origin = sapien.Pose()
    board = finish([0.016, 0.027, 0.037], 0.46)
    cream = finish([0.78, 0.73, 0.6])
    gold = finish([0.57, 0.37, 0.11], 0.3, 0.5)
    box(builder, origin, [-32, 0, 47.4], [1.8, 48, 36], board)
    for y, z in product((-20, 20), (33, 62)):
        cylinder(builder, origin, [-33.5, y, z], 1.8, 1.5, steel)
    for y in range(-10, 11, 2):
        for z in (32, 61):
            cylinder(builder, origin, [-33, y, z], 0.57, 0.35, gold)
    box(builder, origin, [-34, 0, 48], [2.4, 10, 10], black)
    box(builder, origin, [-38, 15, 44], [11, 9, 15], cream)
    box(builder, origin, [-38, -14, 54], [10, 12, 10], black)
    box(builder, origin, [-37, -13, 39], [8, 11, 8], finish([0.026, 0.12, 0.29]))
    for y in (-16, -10):
        cylinder(builder, origin, [-41, y, 39], 1.75, 1, steel)
    cylinder(builder, origin, [-34, -4, 36], 1, 2, finish([1, 0.09, 0.01]))
    cylinder(builder, origin, [-52, -14, 54], 4.7, 21, black)
    cylinder(builder, origin, [-67, -14, 54], 3.2, 11, black)
    for x in range(-63, -73, -2):
        cylinder(builder, origin, [x, -14, 54], 3.8, 1.5, black)

    # Root is 2.4 mm above the work surface. Keep the lower pads flush
    # with its underside even when a different tabletop thickness is used.
    bottom = -2.4 - thickness
    for y in (-40, 40):
        cylinder(builder, origin, [3, y, 16.8], 8, 3.5, black, (0, 0, 1))
        cylinder(builder, origin, [3, y, bottom - 2], 8, 4, steel, (0, 0, 1))
        cylinder(builder, origin, [3, y, bottom - 25], 3.6, 44, steel, (0, 0, 1))
        cylinder(builder, origin, [3, y, bottom - 45], 5, 10, black, (0, 0, 1))
        cylinder(builder, origin, [3, y, bottom - 46], 1.7, 41, steel)
    body = builder.build_render_component()
    for y in (-40, 40):
        for x, z, size in [
            (-21, 23, [59, 12, 11]),
            (-46, bottom / 2 + 5, [12, 12, 39 - bottom]),
            (-21, bottom - 13, [60, 12, 12]),
        ]:
            rounded_case(body, sapien.Pose(np.array([x, y, z]) * .001), size, 4, black)
    cable(body, [(-70, -14, 54), (-90, -15, 50), (-103, -17, 7),
                 (-102, -15, -45), (-118, -14, -520)], 2.25, black)
    _attach(entity, body)


def _servo(scene, entity, black, led):
    # Work in the STS3215 mesh frame so all six case seams follow the
    # installed motor orientations, including the inset gripper servo.
    body = entity.find_component_by_type(sapien.render.RenderBodyComponent)
    motor = next((s for s in body.render_shapes if "sts3215" in getattr(s, "filename", "")), None)
    if motor is None:
        return
    builder = scene.create_actor_builder()
    pose = motor.local_pose
    x, y = np.array([22.7, 12.4]) * motor.scale[:2]
    for z in (-9, 7):
        for sign in (-1, 1):
            box(builder, pose, [0, sign * y, z], [39, 0.14, 0.34], black)
            box(builder, pose, [sign * x, 0, z], [0.14, 18, 0.34], black)
    box(builder, pose, [x, 6, 11], [0.35, 1.8, 1.25], led)
    _attach(entity, builder.build_render_component())


def add_fittings(scene, arm, thickness_m):
    links = {link.name: link.entity for link in arm.links}
    steel = finish([0.52, 0.49, 0.44], 0.27, 0.64)
    black = finish([0.009, 0.011, 0.015], 0.29)
    led = finish([0.015, 0.12, 0.94], 0.22)
    for name in ("base_link", "shoulder_link", "upper_arm_link", "lower_arm_link",
                 "wrist_link", "gripper_link"):
        _servo(scene, links[name], black, led)
    _base(scene, links["base_link"], steel, black, thickness_m * 1000)
    for name in ("upper_arm_link", "lower_arm_link", "wrist_link", "moving_jaw_so101_v1_link"):
        _pivot(scene, links[name], steel, black, name.startswith("moving_jaw"))
