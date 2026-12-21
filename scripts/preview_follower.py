"""Render two SO-101 detail views using the station meshes and area lights."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import sapien

from scripts.reconstruct_lift import configure_renderer
from scripts.replay_ta_fixed import replay_env
from scripts.view_ta import traced_view
from so101.config import compose_run


def look_at(target, offset):
    forward = -np.asarray(offset) / np.linalg.norm(offset)
    left = np.cross([0, 0, 1], forward)
    left /= np.linalg.norm(left)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((forward, left, np.cross(forward, left)))
    pose[:3, 3] = target + offset
    return sapien.Pose(pose)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("output/so101-detail"))
    parser.add_argument("--setup", choices=["station_8490", "station_8491"], default="station_8490")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = compose_run("reconstruct_lift").renderer
    configure_renderer(cfg.backend)
    env = replay_env("lift", 0, args.setup)
    try:
        env.capture_images = False
        env.reset(seed=0)
        arm = env.world.right
        camera = env.world.scene.add_camera("Detail", 1152, 960, 0.61, 0.005, 3)
        # Frozen inspection poses in URDF joint order, including jaw angle.
        for name, angles, center, offset in [
            ("wrist", [0, -54, 58, 77, 12, 35], [0.085, 0, 0.117], [0.30, 0.36, 0.27]),
            ("base", [0, -78, 83, 60, 8, 19], [0.052, 0, 0.08], [-0.32, -0.38, 0.33]),
        ]:
            arm.set_qpos(np.deg2rad(angles))
            pose = look_at(arm.root_pose.p + center, offset)
            frames = traced_view(env, camera, pose, cfg, "overhead")
            rgb = next(frame for frame in frames if frame is not None)
            path = args.out / f"{name}.png"
            if not cv2.imwrite(str(path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                raise OSError(path)
    finally:
        env.close()


if __name__ == "__main__":
    main()
