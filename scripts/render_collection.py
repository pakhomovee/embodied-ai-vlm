"""Render both sides of the Figure 3 blocks in catalogue order."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import sapien

from gallery import frame
from so101.config import compose_run
from so101.simulator.objects import block_catalog, build_block
from so101.simulator.setup import station_from
from so101.simulator.station import configure_scene


def render_collection(cfg):
    output = Path(cfg.output).resolve()
    setup = station_from(cfg.setup)
    blocks = sorted((b for b in block_catalog(setup.objects).values() if b.symbols),
                    key=lambda b: b.symbols[0])
    rows = (len(blocks) + cfg.columns - 1) // cfg.columns
    scene = sapien.Scene()
    configure_scene(scene, setup.scene)
    if "renderer" in cfg:
        from so101.simulator.ray_backend import configure_renderer
        from reconstruct_lift import lit_scene, rgb_frame, scene_meshes, sensor
        configure_renderer(cfg.renderer.backend)
        floor = scene.create_actor_builder()
        thickness = setup.layout.table_thickness_m
        floor.add_box_visual(sapien.Pose([0, 0, -thickness]),
                             [setup.layout.table_depth_m] * 2 + [thickness], setup.layout.table_rgb)
        floor.build_static(name="Tabletop")
    else:
        scene.add_ground(0)
    width, height = cfg.panel_px
    fovy = np.deg2rad(cfg.fovy_deg)
    camera = scene.add_camera("Collection", width, height, fovy,
                              setup.cameras.rig.near_m, setup.cameras.rig.far_m)
    top_z = max(b.size_cm[2] for b in blocks) / 100
    span_y = max(rows, cfg.columns * height / width) * cfg.spacing_m
    pose = np.eye(4)
    pose[:3, :3] = [[0, 1, 0], [0, 0, -1], [-1, 0, 0]]
    pose[2, 3] = top_z + span_y / (2 * np.tan(fovy / 2))
    camera.entity.pose = sapien.Pose(pose)

    pieces = []
    for index, block in enumerate(blocks):
        row, col = divmod(index, cfg.columns)
        xy = ((cfg.columns / 2 - .5 - col) * cfg.spacing_m,
              (row + .5 - rows / 2) * cfg.spacing_m)
        piece = build_block(scene, block, xy, setup.objects)
        pieces.append((piece, xy, block.size_cm[2] / 100))

    def photograph():
        if "renderer" not in cfg:
            return frame(scene, camera)
        meshes = scene_meshes(scene, cfg.renderer, {block.name for block in blocks})
        traced = lit_scene(meshes, cfg.renderer, cfg.renderer.rigs[cfg.light_rig],
                           offset=-np.asarray(cfg.renderer.aim_m))
        rgb = rgb_frame(traced, sensor(camera), camera, None, cfg.renderer)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    reverse = photograph()
    # Rotate each actor through a half-turn about its local x axis and rest
    # its opposite face at the same height. Physics is frozen for the sheet.
    for piece, xy, height_m in pieces:
        piece.pose = sapien.Pose([*xy, height_m], [0, 1, 0, 0])
    front = photograph()
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), np.hstack([front, reverse])):
        raise OSError(output)
    print(f"Rendered {len(blocks)} letter/symbol pairs to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raytraced", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()
    preset = "collection_raytraced" if args.raytraced else "render_collection"
    render_collection(compose_run(preset, args.overrides))
