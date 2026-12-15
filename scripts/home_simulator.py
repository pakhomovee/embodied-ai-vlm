"""Render the current MT-01 home cameras in SAPIEN without opening hardware."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import sapien

from so101.simulator.lift_env import LiftEnv
from so101.simulator.stack_env import StackEnv
from scripts.mt01_home_scene import STARTS, reset_home

CONFIG = Path(__file__).resolve().parents[1] / "configs"
# OpenCV optical axes expressed in SAPIEN camera coordinates.
OPTICAL = np.array([[0., 0., 1.], [-1., 0., 0.], [0., -1., 0.]])


def front_map(st, calibration):
    """Project course pixels to a 14.5 mm plane and then to the original iPhone feed."""
    c = st.cameras
    K = np.array([[c.fx_px, 0.0, c.cx_px], [0.0, c.fy_px, c.cy_px], [0.0, 0.0, 1.0]])
    uv = np.indices((c.height_px, c.width_px), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    norm = cv.undistortPoints(uv.reshape(-1, 1, 2), K, np.array(c.distortion)).reshape(-1, 2)
    y0 = (
        st.layout.working_width_m
        - c.front_from_left_m
        - st.layout.mount_edge_margin_m
        - st.layout.mount_width_m / 2
    )
    xy = norm[:, ::-1] * (c.front_height_m - 0.0145) + [c.front_from_near_m, y0]
    points = np.c_[xy * 1000, np.full(len(xy), 14.5)]
    t = np.asarray(calibration["camera_to_table_sapien_m"])
    local = (points / 1000 - t[:3, 3]) @ t[:3, :3]
    optical = local[:, [2, 1, 0]] * [-1, 1, 1]
    raw = cv.projectPoints(optical, np.zeros(3), np.zeros(3), np.array(calibration["raw_K"]),
                           np.array(calibration["raw_distortion_k1_k2_p1_p2_k3"]))[0]
    return raw.reshape(uv.shape).astype("float32")


def virtual_front(env):
    calibration = json.loads((CONFIG / "mt01_home_front.json").read_text())
    # Rotate the landscape phone axes into SAPIEN's forward, left, up convention.
    k = np.array(calibration["raw_K"])
    t = np.array(calibration["camera_to_table_sapien_m"])
    t[:3, :3] = t[:3, :3] @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    cam = env.world.scene.add_camera("side", 1280, 720, 2 * np.arctan(360 / k[1, 1]), 0.01, 10.0)
    cam.entity.pose = sapien.Pose(t.astype(np.float32))
    cam.set_perspective_parameters(0.01, 10.0, k[0, 0], k[1, 1], k[0, 2] + 0.5, k[1, 2] + 0.5, 0.0)
    grid = front_map(env.station, calibration=calibration)
    dist = np.array(calibration["raw_distortion_k1_k2_p1_p2_k3"])
    source = cv.undistortPoints(grid.reshape(-1, 1, 2), k, dist, P=k).reshape(grid.shape)
    source[np.any((grid < 0) | (grid > [1279, 719]), axis=2)] = -10
    return cam, source


def warp(image, uv):
    return cv.remap(
        image, uv, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=(187, 179, 168)
    )


def wrist_grid(fit):
    """Map training pixels to rectified home pixels at the plane of the fingertips."""
    k = np.asarray(fit["K"])
    desired = np.array(fit["training_mount_sapien_m"])
    desired[:3, 3] *= 1000
    desired[:3, :3] = desired[:3, :3] @ OPTICAL
    measured = np.asarray(fit["gripper_from_opencv_camera_mm"])
    w, h = fit["size"]
    v, u = np.indices((h, w))
    homogeneous = np.stack([u, v, np.ones_like(u)], axis=-1)
    rays = np.einsum("ij,hwj->hwi", desired[:3, :3] @ np.linalg.inv(k), homogeneous)
    if np.any(rays[..., 2] >= 0):
        raise ValueError("Target plane is outside the wrist view")
    depth = (-fit["home_plane_mm"] - desired[2, 3]) / rays[..., 2]
    pts = desired[:3, 3] + rays * depth[..., None]
    xyz = np.einsum("ji,hwj->hwi", measured[:3, :3], pts - measured[:3, 3])
    if np.any(xyz[..., 2] <= 0):
        raise ValueError("Source rays are behind the wrist camera")
    pixels = np.einsum("ij,hwj->hwi", k, xyz)
    return (pixels[..., :2] / pixels[..., 2:]).astype(np.float32)


def remap_wrist(frame, grid):
    """The input is already rectified with the USB lens calibration."""
    if frame.shape[:2] != grid.shape[:2]:
        raise ValueError("Unexpected rectified wrist frame size")
    return cv.remap(frame, grid, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


def virtual_wrist(env, fit):

    pose = np.array(fit["gripper_from_opencv_camera_mm"])
    pose[:3, :3] = pose[:3, :3] @ OPTICAL.T
    pose[:3, 3] /= 1000
    holder = next(link.entity for link in env.world.right.links if link.name == "gripper_link")
    c = env.station.cameras
    camera = env.world.scene.add_mounted_camera(
        "home_wrist", holder, sapien.Pose(pose), *fit["size"],
        np.deg2rad(c.wrist_fovy_deg), c.rig.near_m, c.rig.far_m,
    )
    k = np.array(fit["K"])
    camera.set_perspective_parameters(
        c.rig.near_m, c.rig.far_m, k[0, 0], k[1, 1], k[0, 2] + 0.5, k[1, 2] + 0.5, 0.0
    )
    return camera


def rgb(camera):
    camera.take_picture()
    return (camera.get_picture("Color")[:, :, :3].clip(0, 1) * 255).astype(np.uint8)


def reset_with_home_cameras(env, centers):
    """Set up the calibrated camera pair for this episode, including subsequent steps."""
    if set(centers) != set(env.roles):
        raise ValueError(f"{env.task} needs cube centers for {env.roles}")
    fit = json.loads((CONFIG / "mt01_home_wrist.json").read_text())
    grid = wrist_grid(fit)
    reset_home(env, centers)
    front, source = virtual_front(env)
    wrist = virtual_wrist(env, fit)
    scene = env.world.scene

    def images(dual_arm=False):
        assert not dual_arm
        scene.update_render()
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
