"""Home surface meshes. Coordinates and mesh displacements are in metres."""

from pathlib import Path

import numpy as np
import sapien
from sapien import render

from . import camera_hardware as hardware
from .cameras import _wrist_board, wrist_board_pose

ASSETS = Path(__file__).resolve().parents[3] / "assets/home_copy"


def material(name, roughness=0.73):
    mat = render.RenderMaterial(roughness=roughness, specular=0.2)
    mat.base_color_texture = render.RenderTexture2D(
        str(ASSETS / f"{name}.png"), address_mode="mirror"
    )
    return mat


def panel(actor, name, corner, right, up, repeat=(1, 1)):
    p, u, v = np.array([corner, right, up])
    normal = np.cross(u, v)
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]]) * repeat
    body = render.RenderBodyComponent()
    body.attach(
        render.RenderShapeTriangleMesh(
            [p, p + u, p + u + v, p + v],
            [[0, 1, 2], [0, 2, 3]],
            [normal / np.linalg.norm(normal)] * 4,
            uv,
            material(name),
        )
    )
    actor.add_component(body)


def surroundings(scene, table):
    panel(table, "table", [0, -0.4, 0.00005], [0.6, 0, 0], [0, 0.8, 0])
    room = scene.create_actor_builder().build_static(name="room")
    panel(room, "wall", [0.606, 1.5, -0.74], [0, -3, 0], [0, 0, 2], (4, 2))
    panel(room, "wall", [-2, 1.49, -0.74], [2.606, 0, 0], [0, 0, 2], (3, 2))
    panel(room, "floor", [-2, -1.5, -0.74], [3, 0, 0], [0, 3, 0], (12, 4))
    # Curved seat alongside the clamped end of the desk.
    a = np.linspace(0, 2 * np.pi, 81)
    rim = np.stack((np.cos(a), np.sin(a)), axis=1)
    xy = np.vstack(([0.0, 0.0], np.sign(rim) * abs(rim) ** 0.7))
    vertices = np.column_stack((xy * [0.204, 0.218] + [-0.235, 0.06], np.full(len(xy), -0.29)))
    seat = render.RenderBodyComponent()
    seat.attach(
        render.RenderShapeTriangleMesh(
            vertices,
            [[0, i, i + 1] for i in range(1, len(xy) - 1)],
            [[0, 0, 1]] * len(xy),
            0.5 + xy * [1.5, 1.0],
            material("chair"),
        )
    )
    room.add_component(seat)


def block_mesh(color, half, radius=0.00065):
    """Rounded wood edges, with a continuous normal through each bevel."""
    a = half - radius
    grid = [-half, -a - radius * 0.45, -a, a, a + radius * 0.45, half]
    points, normals, faces, uv = [], [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            for i, x in enumerate(grid):
                for j, y in enumerate(grid):
                    p = np.roll([x, sign * y, sign * half], axis)
                    core = p.clip(-a, a)
                    normal = (p - core) / np.linalg.norm(p - core)
                    k, n = len(points), len(grid)
                    if i and j:
                        faces.extend([[k - n - 1, k - 1, k], [k - n - 1, k, k - n]])
                    points.append(core + radius * normal)
                    normals.append(normal)
                    uv.append([0.5 + x / (2 * half), 0.5 + y / (2 * half)])
    return render.RenderShapeTriangleMesh(points, faces, normals, uv, material(color))


def dress(scene, arm, rig):
    # Rebuild just the visual STL layer. Keep split jaw collisions, inertia,
    # fasteners and controller geometry intact, including the reflected carrier.
    pla, servo = material("pla"), material("servo", 0.47)
    links = {link.name: link.entity for link in arm.links}
    for entity in links.values():
        old = entity.find_component_by_type(render.RenderBodyComponent)
        if old is None:
            continue
        new = render.RenderBodyComponent()
        for mesh in old.render_shapes:
            for part in mesh.parts:
                v = part.vertices * mesh.scale
                normal = part.get_vertex_normal() / mesh.scale
                normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-10)
                triangles = part.triangles.reshape(-1, 3)
                if np.prod(mesh.scale) < 0:
                    triangles = triangles[:, ::-1].copy()
                uv = v @ np.array([[19, 0], [4, 21], [9, 17]])
                finish = pla if part.material.base_color[0] > 0.25 else servo
                shape = render.RenderShapeTriangleMesh(v, triangles, normal, uv, finish)
                shape.local_pose = mesh.local_pose
                new.attach(shape)
        entity.remove_component(old)
        entity.add_component(new)
    board = wrist_board_pose()
    _wrist_board(scene, links["gripper_link"], board, rig, "assets/home_copy/pcb.png", length_mm=10)
    hardware.wire_arm(
        scene,
        arm,
        board,
        detailed=True,
        wrist_loop=[
            (-9, 55, 33),
            (-24, 43, 59),
            (-35, 20, 76),
            (-29, 0, 66),
            (-17, -8, 44),
            (0, 0, 0),
        ],
        servo_colors=([0.015, 0.012, 0.014], [0.55, 0.012, 0.009], [0.79, 0.74, 0.66]),
    )
    pads = scene.create_actor_builder()
    for y in (-40, 40):
        hardware.cylinder(
            pads,
            sapien.Pose(),
            [3, y, 18.6],
            8.3,
            2,
            hardware.finish([0.94, 0.18, 0.012]),
            (0, 0, 1),
        )
    links["base_link"].add_component(pads.build_render_component())
