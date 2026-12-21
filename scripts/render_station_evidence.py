"""Render independently registered held-out views and same-state relighting evidence."""

import argparse
import json

import cv2
import numpy as np
import sapien

from scripts import replay_ta_fixed as replay
from so101.simulator.walkthrough import scanned_scene
from so101.simulator.wrist import OPTICAL


def heldout(station, out):
    scan = scanned_scene(station)
    eye = scan.add_camera("Phone", 720, 1280, 0.9, 0.005, 5)
    result = json.loads((out / "registration.json").read_text())
    K = np.array(result["intrinsic"])
    d = np.array(result["distortion"])
    eye.set_perspective_parameters(0.005, 5.0, K[0, 0], K[1, 1], K[0, 2], K[1, 2], 0.0)
    for frame, entry in result["views"].items():
        if "unresolved" in entry:
            continue
        pose = np.eye(4)
        pose[:3, :3] = np.array(entry["world_to_opencv_rotation"]).T @ OPTICAL.T
        pose[:3, 3] = entry["camera_center_m"]
        eye.entity.pose = sapien.Pose(pose)
        scan.update_render()
        eye.take_picture()
        sim = (eye.get_picture("Color")[:, :, :3][:, :, ::-1].clip(0, 1) * 255).astype(
            "uint8"
        )
        real = cv2.imread(str(out / "held_out" / f"{int(frame):05d}.jpg"))
        real = cv2.undistort(real, K, d)
        tiles = [
            cv2.resize(im, (360, 640))
            for im in (real, sim, cv2.addWeighted(real, 0.5, sim, 0.5, 0))
        ]
        sheet = np.hstack(tiles)
        for x, label in [(8, "Held-out phone"), (368, "Dense scan"), (728, "Overlay")]:
            cv2.putText(sheet, label, (x, 30), 0, 0.7, (30, 120, 255), 2, cv2.LINE_AA)
        cv2.imwrite(str(out / f"phone-{frame}-comparison.jpg"), sheet)


def relight(station, out):
    from scripts.reconstruct_lift import (
        configure_renderer,
        lit_scene,
        rgb_frame,
        scene_meshes,
        sensor,
        write_rgb,
    )
    from so101.config import compose_run

    settings = compose_run("reconstruct_lift").renderer
    configure_renderer("auto")
    settings.samples = 128
    env = replay.replay_env("sort", 23, station)
    try:
        row = replay.cases(station)["sort", 23]
        path, requests = replay.initialize(env, row)
        ticks = replay.replay_frames(env, path, requests, stop_at_terminal=False)
        for _ in range(232):
            next(ticks)
        world = env.world
        world.scene.update_render()
        meshes = scene_meshes(
            world.scene,
            settings,
            {cube.body.entity.name for cube in env.cubes.values()}, use_material_roughness=True,
        )
        cameras = [
            ("front", world.front, world.front_map),
            ("left-wrist", world.left_wrist, None),
        ]
        for rig in ("overhead", "side"):
            scene = lit_scene(meshes, settings, settings.rigs[rig])
            for name, camera, mapping in cameras:
                rgb = rgb_frame(scene, sensor(camera), camera, mapping, settings)
                write_rgb(out / f"mitsuba-{rig}-{name}.png", rgb)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station", choices=replay.WALKTHROUGHS)
    parser.add_argument("--relight", action="store_true")
    args = parser.parse_args()
    out = replay.ROOT / "runs/walkthroughs" / args.station
    heldout(args.station, out)
    if args.relight:
        relight(args.station, out)
