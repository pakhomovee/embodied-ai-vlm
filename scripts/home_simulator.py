"""Render the current MT-01 home cameras in SAPIEN without opening hardware."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from scripts.mt01_grasp_study import LENS, virtual_front
from scripts.mt01_home_scene import STARTS, reset_home, warp
from scripts.mt01_wrist_projection import FIT, remap_wrist, wrist_grid
from scripts.mt01_wrist_rollout import extra_views
from scripts.verify_follower_pose import simulation_camera
from so101.simulator.lift_env import LiftEnv
from so101.simulator.stack_env import StackEnv


def rgb(camera):
    camera.take_picture()
    return (camera.get_picture("Color")[:, :, :3].clip(0, 1) * 255).astype(np.uint8)


def reset_with_home_cameras(env, centers):
    """Replace the historical camera pair for this episode, including subsequent steps."""
    lens = json.loads(LENS.read_text())
    fit = json.loads(FIT.read_text())
    fit["projection_plane_z_mm"] = -fit["home_plane_mm"]
    grid = wrist_grid(lens, fit)
    camera = simulation_camera(lens, {**fit, "tip_projection_px": None})
    env.capture_images = False
    reset_home(env, centers)
    front, source = virtual_front(env, zoom=1.0)
    wrist = extra_views(env, camera)["fitted"]

    def images(dual_arm=False):
        assert not dual_arm
        env.world.scene.update_render()
        return {"front": warp(rgb(front), source), "wrist": remap_wrist(rgb(wrist), grid)}

    env.world.images = images
    env.capture_images = True
    return front, wrist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=STARTS, default="lift")
    parser.add_argument("--layout", type=int, default=1, help="One-based placement number")
    parser.add_argument("--out", type=Path, default=Path("output/home-simulator"))
    args = parser.parse_args()
    layouts = STARTS[args.task]
    if not 1 <= args.layout <= len(layouts):
        parser.error(f"--layout must be between 1 and {len(layouts)}")
    env = LiftEnv() if args.task == "lift" else StackEnv()
    try:
        front, wrist = reset_with_home_cameras(env, layouts[args.layout - 1])
        frames = env.world.images()
        frames.update(phone=rgb(front), wrist_native=rgb(wrist))
        args.out.mkdir(parents=True, exist_ok=True)
        for name, frame in frames.items():
            path = args.out / f"{name}.png"
            if not cv.imwrite(str(path), cv.cvtColor(frame, cv.COLOR_RGB2BGR)):
                raise OSError(f"Could not write {path}")
            print(f"{path} ({frame.shape[1]} x {frame.shape[0]})")
    finally:
        env.close()


if __name__ == "__main__":
    main()
