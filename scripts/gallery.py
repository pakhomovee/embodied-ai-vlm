"""Render the SO-101 asset catalogue with SAPIEN."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import sapien

from so101.simulator.cameras import add_front_camera, add_wrist_camera
from so101.simulator.setup import compose_run, station_from
from so101.simulator.station import build_table, build_followers, configure_scene
from so101.simulator.objects import block_catalog, build_block, build_tape


def look_at(eye, target):
    forward = np.subtract(target, eye)
    forward /= np.linalg.norm(forward)
    left = np.cross([0, 0, 1], forward)
    left /= np.linalg.norm(left)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((forward, left, np.cross(forward, left)))
    matrix[:3, 3] = eye
    return sapien.Pose(matrix)


def frame(scene, camera):
    scene.update_render()
    camera.take_picture()
    rgb = camera.get_picture("Color")[:, :, :3]
    if not np.isfinite(rgb).all() or np.ptp(rgb) == 0:
        raise RuntimeError(f"Empty or invalid frame from {camera.name}")
    return cv2.cvtColor((rgb.clip(0, 1) * 255).astype("uint8"), cv2.COLOR_RGB2BGR)


def gallery(view=False, station=None, run=None):
    if run is None:
        run = compose_run("gallery")
    if station is None:
        station = station_from(run.setup)
    studio = run.studio
    blocks = block_catalog(station.objects)
    scene = sapien.Scene()
    floor = sapien.render.RenderMaterial(base_color=studio.floor_rgba, roughness=studio.floor_roughness)
    # Backdrop for block portraits outside the finite station.
    traced = "renderer" in run
    if traced:
        from so101.simulator.ray_backend import configure_renderer
        from reconstruct_lift import lit_scene, rgb_frame, scene_meshes, sensor
        configure_renderer(run.renderer.backend)
        base = scene.create_actor_builder()
        thickness = station.layout.table_thickness_m
        half_span = studio.clip_m[1]
        base.add_box_visual(sapien.Pose([0, 0, -2 * thickness]),
                            [half_span, half_span, thickness], floor)
        base.build_static(name="Catalogue floor")
        # A flush support at the specimen base gives the portrait a contact shadow.
        # This second backdrop is exported only for the isolated block portraits.
        stage = scene.create_actor_builder()
        stage.add_box_visual(sapien.Pose([*studio.portrait_xy_m, -thickness]),
                             [station.layout.table_depth_m / 2] * 2 + [thickness], floor)
        stage.build_static(name="Portrait stage")
    else:
        scene.add_ground(-station.layout.table_thickness_m, render_material=floor)
    build_table(scene, station.layout)
    configure_scene(scene, station.scene)
    camera = scene.add_camera("Catalogue", *studio.resolution_px, np.deg2rad(studio.fovy_deg), *studio.clip_m)

    names = {block.name for block in blocks.values()}

    def capture(cam, sample_map=None, specimen=None):
        if traced:
            include = {specimen, "Portrait stage"} if specimen else {
                body.entity.name for body in scene.render_system.render_bodies
                if body.entity.name != "Portrait stage"
            }
            meshes = scene_meshes(scene, run.renderer, names, include)
            offset = np.subtract([*studio.portrait_xy_m, 0], run.renderer.aim_m) if specimen else (0, 0, 0)
            world = lit_scene(meshes, run.renderer, run.renderer.rigs[run.light_rig], offset)
            image = cv2.cvtColor(rgb_frame(world, sensor(cam), cam, sample_map, run.renderer),
                                 cv2.COLOR_RGB2BGR)
            strength = run.renderer.denoise_strength
            if strength > 0:
                image = cv2.fastNlMeansDenoisingColored(image, None, strength, strength)
            return image
        image = frame(scene, cam)
        if sample_map is not None:
            image = cv2.remap(image, sample_map, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return image

    def photograph(target, offset, specimen=None):
        eye = np.add(target, offset)
        camera.entity.pose = look_at(eye, target)
        return capture(camera, specimen=specimen)

    build_tape(scene, station.layout)
    tape = photograph(studio.tape_target_m, studio.tape_offset_m)
    arm, other = build_followers(scene, station.layout, station.arm)
    wrist = add_wrist_camera(scene, arm, station.cameras)
    add_wrist_camera(scene, other, station.cameras)
    bounds = np.array([link.get_global_aabb_fast() for link in arm.get_links()
                       if link.get_collision_shapes()])
    center = (bounds[:, 0].min(axis=0) + bounds[:, 1].max(axis=0)) / 2
    arm_image = photograph(center, studio.arm_offset_m)

    home = arm.get_qpos().copy()
    arm.set_qpos(np.zeros_like(home))
    wrist_pose = wrist.entity.pose
    wrist_image = photograph(wrist_pose.p, wrist_pose.to_transformation_matrix()[:3, :3] @
                             np.array(studio.wrist_offset_m))
    arm.set_qpos(home)
    front, sampling_map = add_front_camera(scene, station)
    rig_image = photograph(studio.rig_target_m, studio.rig_offset_m)
    cube = build_block(scene, blocks[studio.front_block], studio.front_block_xy_m, station.objects)
    front_view = capture(front, sampling_map)
    scene.remove_entity(cube)
    tiles = []
    for index, block in enumerate(blocks.values()):
        # Portraits use a common camera distance so the block scale is comparable.
        # Move the photographed specimen into the taped scene for the front view.
        entity = build_block(scene, block, studio.portrait_xy_m, station.objects)
        image = photograph([*studio.portrait_xy_m, studio.portrait_target_z_m], studio.portrait_offset_m, block.name)
        dims = " x ".join(f"{n:g}" for n in block.size_cm)
        tiles.append((block.name, f"{dims} cm", image))
        row, column = divmod(index, studio.grid_cols)
        entity.pose = sapien.Pose([studio.grid_origin_m[0] + row * studio.grid_spacing_m[0],
                                   studio.grid_origin_m[1] + column * studio.grid_spacing_m[1], 0])
    if view:
        viewer = scene.create_viewer()
        viewer.set_camera_xyz(*studio.viewer_xyz_m)
        viewer.set_camera_rpy(*studio.viewer_rpy_rad)
        while not viewer.closed:
            scene.update_render()
            viewer.render()

    return [
        ("SO-101 follower", "5 arm joints + gripper", arm_image),
        ("Wrist RGB camera", f"Follower mount  /  {station.cameras.wrist_fovy_deg:g} deg vertical FOV", wrist_image),
        ("Overhead camera rig", "Desk boom  /  estimated housing", rig_image),
        ("Front RGB camera", f"Sensor view  /  {100 * station.cameras.front_height_m:g} cm above table", front_view),
        ("Boundary tape", f"{100 * station.layout.tape_width_m:g} cm wide  /  visual markings", tape),
        *tiles,
    ]


def write_sheet(tiles, output, sheet_config=None):
    s = compose_run("gallery").sheet if sheet_config is None else sheet_config
    width, height = s.tile_px
    image_width = width - 2 * s.inset_px
    rows = (len(tiles) + s.columns - 1) // s.columns
    sheet = np.full((s.header_px + rows * height, width * s.columns, 3), s.background_gray, np.uint8)

    def label(value, xy, size, color, weight):
        cv2.putText(sheet, value, xy, cv2.FONT_HERSHEY_SIMPLEX, size, tuple(color),
                    weight, cv2.LINE_AA)

    label("SO-101  /  Object gallery", tuple(s.title_xy_px), s.title_scale, s.heading_bgr, s.heading_weight_px)
    label("SAPIEN    /    Block dimensions: width x depth x height",
          tuple(s.subtitle_xy_px), s.subtitle_scale, s.subtitle_bgr, s.detail_weight_px)
    for index, (name, detail, image) in enumerate(tiles):
        row, col = divmod(index, s.columns)
        x, y = col * width + s.inset_px, s.header_px + row * height
        # Preserve the aspect ratio of both the catalogue and the front sensor.
        h, w = image.shape[:2]
        scale = min(image_width / w, s.image_height_px / h)
        resized = cv2.resize(image, (round(w * scale), round(h * scale)),
                             interpolation=cv2.INTER_AREA)
        h, w = resized.shape[:2]
        left = x + (image_width - w) // 2
        sheet[y:y+h, left:left+w] = resized
        label(name, (x + s.name_xy_px[0], y + s.name_xy_px[1]), s.name_scale, s.heading_bgr, s.heading_weight_px)
        label(detail, (x + s.detail_xy_px[0], y + s.detail_xy_px[1]), s.detail_scale, s.detail_bgr, s.detail_weight_px)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), sheet):
        raise OSError(f"Could not write {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--raytraced", action="store_true", help="Render the photorealistic gallery")
    parser.add_argument("--view", action="store_true", help="Inspect the assembled objects in the SAPIEN viewer")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides, e.g. setup=track1")
    args = parser.parse_args()
    cfg = compose_run("gallery_raytraced" if args.raytraced else "gallery", args.overrides)
    output = (args.output or Path(cfg.output)).resolve()
    write_sheet(gallery(args.view or cfg.view, run=cfg), output, cfg.sheet)
    print(output)
