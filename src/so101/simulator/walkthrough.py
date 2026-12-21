"""Static textured scans in the simulator table coordinate system."""

from pathlib import Path

import sapien


def scanned_scene(station):
    scene = sapien.Scene()
    scene.set_ambient_light([0.85] * 3)
    scene.add_directional_light([0.2, 0.2, -1], [0.45] * 3, shadow=False)
    builder = scene.create_actor_builder()
    root = Path(__file__).resolve().parents[3] / "assets/stations" / station
    material = sapien.render.RenderMaterial(roughness=0.8)
    material.base_color_texture = sapien.render.RenderTexture2D(
        str(root / "scan-color.jpg")
    )
    builder.add_visual_from_file(str(root / "whole-scan.obj"), material=material)
    builder.build_static(name="Walkthrough scan")
    return scene


def set_walkthrough_pose(env, station):
    """Pose articulated review geometry at the photographed instant without stepping physics."""
    import json

    import numpy as np

    root = Path(__file__).resolve().parents[3] / "assets/stations" / station
    estimate = json.loads((root / "walkthrough-pose.json").read_text())
    for side, drive in env.drives.items():
        fit = estimate[side]
        drive.arm.set_root_pose(sapien.Pose(fit["root_xyz_m"], fit["root_wxyz"]))
        drive.arm.set_qpos(fit["qpos_rad"])
        drive.arm.set_qvel(np.zeros_like(drive.arm.qpos))
    for role, cube in env.cubes.items():
        fit = estimate["cubes"][role]
        yaw = np.deg2rad(fit["yaw_deg"])
        set_cube_face(cube, station, role, [*fit["center_xy_m"], 0.015], yaw)


def set_cube_face(cube, station, role, position, yaw):
    """Orient the printed face as in the walkthrough at a given table position."""
    import numpy as np

    body = cube.body.entity.find_component_by_type(
        sapien.render.RenderBodyComponent
    )
    (visual,) = body.render_shapes
    face = [0, 1, 0, 0]
    if station == "station_8490":
        angle = np.pi / 2 if role == "red" else -np.pi / 2
        face = [np.cos(angle / 2), 0, np.sin(angle / 2), 0]
    center = sapien.Pose(position, [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    cube.body.entity.pose = center * sapien.Pose(q=face) * visual.local_pose.inv()
