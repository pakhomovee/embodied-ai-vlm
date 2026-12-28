"""Visual hardware for the two scanned stations. Dimensions below are in millimetres."""

from itertools import pairwise

import numpy as np
import sapien
from sapien import render


def finish(rgb, roughness=0.46, metallic=0.0):
    return render.RenderMaterial(
        base_color=[*rgb, 1], roughness=roughness, metallic=metallic, specular=0.45
    )


def _surface(body, points, normals, material, pose):
    """Join a rectangular grid, with outward normals given by column cross row."""
    rows, cols = points.shape[:2]
    start = np.arange(rows * cols).reshape(rows, cols)[:-1, :-1].ravel()
    triangles = start[:, None] + np.array([[0, 1, cols], [1, cols + 1, cols]]).reshape(
        1, 6
    )
    vertices = points.reshape(-1, 3) * 0.001
    shape = render.RenderShapeTriangleMesh(
        vertices,
        triangles.reshape(-1, 3),
        normals.reshape(-1, 3),
        np.zeros((len(vertices), 2)),
        material,
    )
    shape.local_pose = pose
    body.attach(shape)


def cable(body, anchors, radius, material, pose=None):
    """Sweep a circular jacket through link-local anchors with a smooth tangent."""
    knots = np.asarray(anchors, dtype=float)
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(knots, axis=0), axis=1))]
    slopes = np.gradient(knots, distance, axis=0)
    t = np.linspace(0, 1, 7, endpoint=False)[:, None]
    sections = []
    for i, (a, b) in enumerate(pairwise(knots)):
        length = distance[i + 1] - distance[i]
        sections.append(
            a
            + (b - a) * t**2 * (3 - 2 * t)
            + length * (slopes[i] * t * (1 - t) ** 2 - slopes[i + 1] * t**2 * (1 - t))
        )
    centers = np.vstack([*sections, knots[-1]])
    tangent = np.gradient(centers, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True)
    # Parallel transport prevents twists where a loop turns back on itself.
    side = np.empty_like(tangent)
    direction = np.eye(3)[np.argmin(abs(tangent[0]))]
    for i, axis in enumerate(tangent):
        direction = direction - axis * (axis @ direction)
        direction /= np.linalg.norm(direction)
        side[i] = direction
    up = np.cross(tangent, side)
    angle = np.linspace(0, 2 * np.pi, 13)[None, :, None]
    normals = side[:, None] * np.cos(angle) + up[:, None] * np.sin(angle)
    _surface(
        body,
        centers[:, None] + radius * normals,
        normals,
        material,
        pose if pose is not None else sapien.Pose(),
    )


def rounded_case(body, pose, size, bevel, material):
    """Filleted housing with planar faces and smooth edges."""
    half = np.array(size) / 2
    core = half - bevel
    for axis in range(3):
        u, v = (axis + 1) % 3, (axis + 2) % 3

        def samples(k):
            edge = np.linspace(core[k], half[k], 5)
            return np.r_[-edge[::-1], edge]

        for sign in (-1, 1):
            points = np.empty((10, 10, 3))
            points[:, :, axis] = sign * half[axis]
            points[:, :, u], points[:, :, v] = np.meshgrid(
                sign * samples(u), samples(v)
            )
            flat = points.clip(-core, core)
            normals = points - flat
            normals /= np.linalg.norm(normals, axis=2, keepdims=True)
            _surface(body, flat + bevel * normals, normals, material, pose)


def offset(parent, xyz):
    return parent * sapien.Pose(np.asarray(xyz) * 0.001)


def cylinder(builder, parent, xyz, radius, length, material, axis=(1, 0, 0)):
    rotation = sapien.math.shortest_rotation([1, 0, 0], axis)
    pose = parent * sapien.Pose(np.asarray(xyz) * 0.001, rotation)
    builder.add_cylinder_visual(pose, radius * 0.001, length * 0.0005, material)


def box(builder, parent, xyz, size, material):
    builder.add_box_visual(offset(parent, xyz), np.asarray(size) * 0.0005, material)


def hinge(builder, pivot, span, dark):
    """Pivot pin, washer and recessed cross head on both rails."""
    origin = sapien.Pose(pivot)
    steel = finish([0.49, 0.46, 0.42], 0.24, 0.7)
    across = (0, 1, 0)
    cylinder(builder, origin, [0, 0, 0], 9, 2 * span + 2, dark, across)
    for sign in (-1, 1):
        cylinder(builder, origin, [0, sign * (span + 1.4), 0], 5.4, 0.9, steel, across)
        cylinder(builder, origin, [0, sign * (span + 2.4), 0], 3.9, 1.3, steel, across)
        for size in ([4.6, 0.2, 0.9], [0.9, 0.2, 4.6]):
            box(builder, origin, [0, sign * (span + 3), 0], size, dark)


def wrist_module(builder, board, length_mm=17.3, *, lead_y=0):
    scale = length_mm / 17.3
    barrel = finish([0.012, 0.014, 0.018], 0.31)
    rim = finish([0.033, 0.035, 0.039], 0.36)
    socket = finish([0.79, 0.73, 0.61])
    box(builder, board, [5, 0, 0], [8, 13, 13], barrel)
    for x, radius, length, paint in [
        (9, 6.5, 3, rim),
        (12, 5.85, 5, barrel),
        (14.5, 6.1, 1, rim),
        (16, 5.7, 2, barrel),
        (17.1, 4.7, 0.3, rim),
        (17.3, 3.65, 0.2, finish([0.006, 0.015, 0.032], 0.1, 0.35)),
    ]:
        cylinder(builder, board, [scale * x, 0, 0], radius, length * scale, paint)
    for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        cylinder(
            builder,
            board,
            [11.8 * scale, 5.8 * np.cos(angle), 5.8 * np.sin(angle)],
            0.28,
            3.9 * scale,
            rim,
        )
    # Keep the traces and surface components visible on the photo mesh.
    box(builder, board, [-2.4, lead_y, -12.4], [2.7, 9.0 if lead_y else 12.6, 4.5], socket)
    box(builder, board, [-3.8, lead_y, -12.9], [0.2, 7, 2.2], rim)


def instrument_board(builder, board, length_mm):
    """Back of a 30 mm camera PCB. Solder, via rows, chips, silkscreen and leads."""
    import cv2

    wrist_module(builder, board, length_mm, lead_y=-4.5)
    box(builder, board, [0, 0, 0], [2, 30, 30], finish([0.016, 0.017, 0.021]))
    chip = finish([0.021, 0.022, 0.027], 0.6)
    box(builder, board, [-1.48, -3, -6.5], [0.8, 8.8, 6.7], chip)
    metal = finish([0.67, 0.63, 0.58], 0.35, 0.4)
    for y in (-12.7, 12.7):
        for z in (-12.7, 12.7):
            cylinder(builder, board, [-1.42, y, z], 1.35, 0.8, metal)
            for size in ([0.12, 1.9, 0.4], [0.12, 0.4, 1.9]):
                box(builder, board, [-1.86, y, z], size, chip)

    # One diffuse layer for submillimetre details. Linear RGB, 10 texels/mm.
    tex = np.full((300, 300, 4), (4, 4, 6, 255), np.uint8)
    ink = (162, 153, 138, 255)
    copper = (104, 84, 56, 255)
    mask = (3, 3, 5, 255)
    for x in (22, 278):
        for y in range(58, 248, 26):
            cv2.circle(tex, (x, y), 9, copper, -1)
            cv2.circle(tex, (x, y), 7, ink, -1)
            cv2.circle(tex, (x, y), 4, mask, -1)
    for x, y in [
        (58, 35),
        (84, 35),
        (61, 61),
        (60, 94),
        (82, 96),
        (90, 123),
        (116, 42),
        (149, 41),
        (176, 42),
        (57, 208),
        (53, 235),
        (102, 233),
    ]:
        cv2.rectangle(tex, (x - 7, y - 10), (x + 7, y + 10), ink, -1)
        cv2.rectangle(tex, (x - 7, y - 6), (x + 7, y + 6), mask, -1)
    for x in range(90, 203, 10):
        cv2.line(tex, (x, 153), (x + 6, 143), ink, 4)
    for x in range(87, 144, 14):
        cv2.rectangle(tex, (x, 262), (x + 9, 272), copper, -1)
    for y in range(177, 235, 8):
        for x in (129, 223):
            cv2.line(tex, (x, y), (x + 8, y), copper, 3)
    mat = finish([1.0, 1.0, 1.0], 0.55)
    mat.base_color_texture = render.RenderTexture2D(tex, "R8G8B8A8Unorm", address_mode="edge")
    shape = render.RenderShapeTriangleMesh(
        np.float32([[-1.07, 15, 15], [-1.07, 15, -15], [-1.07, -15, -15], [-1.07, -15, 15]])
        * 0.001,
        np.uint32([[0, 1, 2], [0, 2, 3]]),
        np.float32([[-1, 0, 0]] * 4),
        np.float32([[0, 0], [0, 1], [1, 1], [1, 0]]),
        mat,
    )
    shape.local_pose = board
    body = builder.build_render_component()
    body.attach(shape)
    return body


def wire_arm(scene, arm, board, *, detailed=False, servo_colors=None, wrist_loop=None):
    """Terminate adjacent runs on the joint axes so they meet throughout rotation."""
    jacket = (finish([.039, .040, .049], .54) if wrist_loop is not None
              else finish([0.012, 0.014, 0.019], 0.32))
    links = {link.name: link.entity for link in arm.links}
    clip = finish([0.81, 0.79, 0.73]) if detailed else jacket
    # Each pitch joint rotates about local Z. Carry the loom outside its end cap.
    runs = {
        "base_link": [
            (-28, 0, 42),
            (-38, 3, 55),
            (-31, 15, 74),
            (-12, 20, 76),
            (22, 14, 79),
            (38.835, 0, 82.4),
        ],
        "shoulder_link": [
            (0, 0, -20),
            (-6, 21, -32),
            (-17, 34, -42),
            (-30.4, 37.72, -54.2),
        ],
        "upper_arm_link": [
            (0, 0, 56),
            (-14, 6, 59),
            (-37, 4, 55),
            (-83, 4, 55),
            (-105, 5, 58),
            (-123, -12, 61),
            (-112.57, -28, 56),
        ],
        "lower_arm_link": [
            (0, 0, 56),
            (-13, -9, 59),
            (-43, -4, 54),
            (-89, -4, 54),
            (-112, -5, 58),
            (-134.9, 5.2, 56),
        ],
        "wrist_link": [
            (0, 0, 56),
            (8, -12, 59),
            (10, -38, 56),
            (16, -57, 57),
            (21, -67, 45),
            (18, -65, 28),
            (0, -61.1, 18.1),
        ],
    }
    servo_runs = {
        "upper_arm_link": [
            (-19, -4, 0),
            (-22, -9, -15),
            (-36, -4, -15),
            (-83, -4, -15),
            (-99, -10, -16),
            (-112.57, -28, -16),
        ],
        "lower_arm_link": [
            (0, 0, -16),
            (-12, 9, -18),
            (-41, 4, -15),
            (-88, 4, -15),
            (-106, 11, -18),
            (-134.9, 5.2, -16),
        ],
        "wrist_link": [
            (0, 0, -16),
            (-12, -6, -16),
            (-18, -23, -10),
            (-16, -39, 3),
            (-10, -45, 16),
        ],
    }
    if detailed:
        # CAD clip throats lie near z=51 mm. The loom crosses each
        # joint on its axis, with the slack loop outside the motor case.
        runs["base_link"][:3] = [(-43, 15, 44), (-52, 16, 59), (-37, 19, 77)]
        runs["upper_arm_link"] = [
            (0, 0, 56), (-11, -2, 52), (-22, -1, 51.5), (-51, 0, 51.5),
            (-68, 0, 50), (-89, 0, 44.8), (-106, 0, 45),
            (-128, -1, 49), (-133, -18, 54), (-112.57, -28, 56),
        ]
        runs["lower_arm_link"] = [
            (0, 0, 56), (-8, 1, 51), (-17, 1, 50), (-40, 0, 50),
            (-62, 0, 46), (-91, 0, 46), (-110, 0, 50),
            (-121, 13, 57), (-134.9, 5.2, 56),
        ]
        runs["wrist_link"][1:-1] = [
            (7, -9, 59), (17, -20, 72), (16, -38, 78),
            (8, -50, 72), (5, -53, 58), (10, -54, 41),
        ]
        servo_runs["upper_arm_link"] = [
            (0, 0, -4), (0, 0, -16), (-16, -5, -17), (-36, -4, -15),
            (-75, -4, -14), (-101, -5, -9), (-122, -6, -10),
            (-132, -20, -14), (-112.57, -28, -16),
        ]
    for name, points in runs.items():
        clips = scene.create_actor_builder()
        if name in ("upper_arm_link", "lower_arm_link"):
            if detailed:
                # The first outer clip is already printed into each STL.
                upper = name == "upper_arm_link"
                outer = [(-52, 51.5), (-95, 45)] if upper else [(-45, 49), (-86, 46)]
                for x, z in outer:
                    box(clips, sapien.Pose(), [x, 0, z + 1.8], [7, 8, 1.5], clip)
                    for y in (-3, 3):
                        box(clips, sapien.Pose(), [x, y, z - 2], [7, 2, 7], clip)
                inner = servo_runs[name][3:5] if upper else servo_runs[name][2:4]
                for x, y, z in inner:
                    box(clips, sapien.Pose(), [x, y, z + 2], [7, 7, 10], clip)
            else:
                for x, y, z in points[2:4]:
                    box(
                        clips,
                        sapien.Pose(),
                        [x, y, z - 1.6],
                        [4, 6, 8],
                        clip,
                    )
                    box(
                        clips,
                        sapien.Pose(),
                        [x, -y, -13],
                        [4, 6, 9],
                        clip,
                    )
        body = clips.build_render_component()
        cable(body, points, 2.0 if detailed else 1.55, jacket)
        if name in servo_runs:
            for index, shift in enumerate((-1.4, 0, 1.4) if detailed else (-0.8, 0.8)):
                insulation = finish(servo_colors[index]) if servo_colors else jacket
                cable(body, np.array(servo_runs[name]) + [0, 0, shift], 0.83, insulation)
        links[name].add_component(body)

    body = render.RenderBodyComponent()
    lead_y = -4.5 if wrist_loop is not None else 0.
    connector = offset(board, [-5, lead_y, -19]).p * 1000
    for y, rgb in zip(
        (2.1, 0.7, -0.7, -2.1),
        ([0.65, 0.02, 0.01], [0.86] * 3, [0.01, 0.38, 0.21], [0.01] * 3),
    ):
        cable(
            body,
            [
                offset(board, [-3.8, lead_y+y, -13]).p * 1000,
                offset(board, [-5.2, lead_y+y, -15]).p * 1000,
                connector + board.to_transformation_matrix()[:3, 1] * y * 0.35,
            ],
            0.46,
            finish(rgb),
        )
    if wrist_loop is not None:
        route = [connector, *wrist_loop]
    elif detailed:
        route = [
            connector,
            (9, 56, 27),
            (34, 69, 45),
            (63, 59, 72),
            (78, 20, 85),
            (67, -17, 75),
            (40, -30, 43),
            (12, -24, 16),
            (0, 0, 0),
        ]
    else:
        route = [
            connector,
            (2, 57, 21),
            (0, 45, 18),
            (-6, 31, 14),
            (-17, 25, 16),
            (-22, 15, 18),
            (-18, 8, 12),
            (0, 0, 0),
        ]
    cable(
        body,
        route,
        1.8 if detailed and wrist_loop is None else 1.35,
        jacket,
    )
    # Slack around the roll housing and the three parallel servo conductors.
    for i in (-1, 0, 1):
        cable(
            body,
            [
                (14, 17, -20),
                (23, 24, -16 + i),
                (29, 24, 2 + i),
                (30, 16, 13 + i),
                (25, 6, 15 + i),
                (20, -11, 10 + i),
                (10, -23, 3 + i),
                (0, -17, -16 + i),
            ],
            0.69,
            finish(servo_colors[i + 1]) if servo_colors else jacket,
        )
    links["gripper_link"].add_component(body)


def overhead_module(builder, origin, pivots, *, compact_lead=False):
    """Sliding clamp, rubber pads, ball head and lead, relative to the optical center."""
    shell = finish([0.027, 0.031, 0.039], 0.38)
    edge = finish([0.053, 0.058, 0.067], 0.35)
    rubber = finish([0.009, 0.011, 0.015], 0.63)
    steel = finish([0.51, 0.48, 0.43], 0.24, 0.73)
    lead = finish([0.016, 0.018, 0.022], 0.35)
    body = render.RenderBodyComponent()
    vertical = (0, 0, 1)

    def case(center, size, radius, material):
        rounded_case(body, offset(origin, center), size, radius, material)

    case([0, 0, 14], [34, 79, 10], 3, shell)
    case([0, 0, 9], [33, 78, 3], 1.3, edge)
    case([0, 0, 7.4], [32, 77, 1.7], 0.8, rubber)
    case([0, 0, 6.3], [9, 47, 2.2], 0.8, shell)
    for side in (-1, 1):
        cylinder(builder, origin, [0, side * 20, 5.1], 1.65, 0.6, edge, vertical)
        box(builder, origin, [0, side * 20, 4.8], [2.1, 0.5, 0.15], rubber)
    for z, radius, length, material in [
        (5.8, 10, 2, shell),
        (3.1, 8.3, 4.3, rubber),
        (1.1, 8.6, 1.2, edge),
        (0.5, 7.5, 0.6, rubber),
        (0.3, 5.8, 0.4, edge),
        (0.1, 5.35, 0.2, finish([0.008, 0.018, 0.032], 0.12, 0.4)),
    ]:
        cylinder(builder, origin, [0, 0, z], radius, length, material, vertical)
    case([0, 0, 24], [29, 48, 10], 2.1, shell)
    for side in (-1, 1):
        case([0, side * 42, 17], [36, 5.5, 24], 2.2, shell)
        box(builder, origin, [0, side * 39.4, 15], [31, 1, 14], rubber)
        for x in (-11, 0, 11):
            box(builder, origin, [x, side * 32, 24], [2.1, 17, 7], edge)
        box(builder, origin, [0, side * 35, 24], [25, 1.6, 7], shell)
        for x in (-5, 5):
            box(builder, origin, [x, side * 17, 29], [2.2, 8, 0.3], rubber)
    cylinder(builder, origin, [0, 0, 31], 12, 4, rubber, vertical)
    cylinder(builder, origin, [0, 0, 37], 11, 10, shell, vertical)
    for angle in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        cylinder(
            builder,
            origin,
            [10.7 * np.cos(angle), 10.7 * np.sin(angle), 37],
            1.3,
            9,
            edge,
            vertical,
        )
    builder.add_sphere_visual(offset(origin, [0, 0, 41]), 0.0076, steel)
    cylinder(builder, origin, [0, 0, 51], 3.5, 16, steel, vertical)
    case([0, 0, 59], [13, 12, 11], 2, shell)
    box(builder, origin, [15, 4, 22], [6, 6, 4], rubber)
    for x in (19, 21, 23):
        cylinder(builder, origin, [x, 4, 22], 2.85, 0.8, shell)
    cylinder(builder, origin, [21, 4, 22], 2.5, 9, lead)
    tip, elbow, foot = (pivots[::-1] - origin.p) * 1000
    cable(
        body,
        [
            (24, 4, 22),
            (31, 5, 28) if compact_lead else (42, 5, 24),
            (29, 9, 35) if compact_lead else (53, 9, 40),
            (19, 14, 40) if compact_lead else (44, 16, 60),
            (3, 16, 45) if compact_lead else (16, 17, 68),
            tip + [-28, 14, 2],
            tip + [-100, 13.5, 1],
            elbow + [65, 13.5, 1],
            elbow + [5, 16, 10],
            elbow + [-8, 15, -14],
            elbow + [8, 13.5, -90],
            foot + [-13, 13.5, 95],
            foot + [-9, 12, 0],
        ],
        1.65,
        lead,
        origin,
    )
    for point in (tip + [-100, 11, 0], elbow + [65, 11, 0]):
        box(builder, origin, point, [5, 10, 9], rubber)
    for point in (elbow + [10, 11, -90], foot + [-11, 11, 95]):
        box(builder, origin, point, [10, 10, 5], rubber)
    return body
