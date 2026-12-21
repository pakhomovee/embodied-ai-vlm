"""One-arm shelf simulation. Uses the same remap and RGB adjustment as the home baseline."""

from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import sapien
from omegaconf import OmegaConf

from so101.actuator.joints import JointDrive
from so101.simulator.cameras import add_wrist_camera
from so101.simulator.cube_env import Cube
from so101.simulator.objects import Block, build_block
from so101.simulator.pickup import PickupTracker
from so101.simulator.station import _add_follower, configure_scene

cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / "configs/mt01_home.yaml")
mm = 0.001


def plane_part(builder, xy, size, rgb, z_mm, thickness_mm=0.1, collision=False):
    pos = sapien.Pose([xy[0] * mm, xy[1] * mm, z_mm * mm])
    half = np.array([*size, thickness_mm]) * mm / 2
    builder.add_box_visual(pos, half, rgb)
    if collision:
        builder.add_box_collision(pos, half)


def add_tape(scene):
    x, y = cfg.opening_center_mm
    w, d = cfg.opening_width_depth_mm
    t = cfg.tape_mm
    far = x + d / 2 + t
    b = scene.create_actor_builder()
    black = [0.009, 0.009, 0.009]
    for s in (-1, 1):
        plane_part(b, [x + s * (d + t) / 2, y], [t, w], black, 0.06)
    plane_part(b, [far / 2, y + (w + t) / 2], [far, t], black, 0.06)
    plane_part(b, [x, y - (w + t) / 2], [d + 2 * t, t], black, 0.06)
    return b.build_static(name="Boundary tape")


def make_scene(st):
    scene = sapien.Scene()
    for attr in ("light_direction", "light_rgb", "ambient_rgb"):
        setattr(st.scene, attr, cfg[attr])
    configure_scene(scene, st.scene)
    b = scene.create_actor_builder()
    plane_part(
        b,
        [cfg.table_depth_mm / 2, 0],
        [cfg.table_depth_mm, cfg.table_width_mm],
        cfg.table_rgb,
        -10,
        20,
        True,
    )
    table = b.build_static(name="Tabletop")
    w, h = cfg["output_size"]
    K = np.array(cfg["output_K"])
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    cam = scene.add_camera("iPhone crop", w, h, 2 * np.arctan(h / (2 * fy)), 0.01, 10.0)
    cam.set_perspective_parameters(0.01, 10.0, fx, fy, cx + 0.5, cy + 0.5, 0.0)
    cam.entity.pose = sapien.Pose(np.asarray(cfg["camera_to_table_sapien_m"], dtype=np.float32))
    return scene, table, cam


def course_map(st, calibration, z=0.0145):
    """Project course pixels to cube center height, then into the shelf crop.
    Works on RGB. The map is fixed throughout an episode, without object or arm state.
    """
    c = st.cameras
    cK = np.array([[c.fx_px, 0.0, c.cx_px], [0.0, c.fy_px, c.cy_px], [0.0, 0.0, 1.0]])
    pixels = np.indices((c.height_px, c.width_px), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    norm = cv.undistortPoints(pixels.reshape(-1, 1, 2), cK, np.asarray(c.distortion)).reshape(-1, 2)
    y0 = (
        st.layout.working_width_m
        - c.front_from_left_m
        - (st.layout.mount_edge_margin_m + st.layout.mount_width_m / 2)
    )
    scene = np.c_[norm[:, 1], norm[:, 0], np.zeros(len(norm))] * (c.front_height_m - z) + [
        c.front_from_near_m,
        y0,
        z,
    ]
    camera = np.asarray(calibration["camera_to_table_sapien_m"])
    local = np.einsum("ij,jk->ik", scene - camera[:3, 3], camera[:3, :3])
    optical = local[:, [1, 2, 0]] * [-1, -1, 1]
    xy = np.einsum("ij,kj->ik", optical, np.asarray(calibration["output_K"]))
    uv = (xy[:, :2] / xy[:, 2:]).reshape(pixels.shape).astype("float32")
    if not np.isfinite(uv).all():
        raise ValueError("Non-finite image map")
    return uv


def warp(image, uv):
    return cv.remap(
        image, uv, None, cv.INTER_LINEAR, borderMode=cv.BORDER_CONSTANT, borderValue=(187, 179, 168)
    )


def balance(frame):
    # Table/arm white balance, then adjust the saturated red & green ranges
    # to approximate the brighter course blocks. Does not use object masks or pose.
    r, g, b = cv.split(frame)
    base = cv.LUT(
        frame, np.clip(np.arange(256)[:, None] * [1.20, 1.26, 1.34] + 4, 0, 255).astype("uint8")[None, :, :]
    )
    red = r.astype(np.int16) - cv.max(g, b) > 35
    green = g.astype(np.int16) - cv.max(r, b) > 16
    base[red] = np.clip(frame[red] * [1.60, 1.55, 1.60] + 7, 0, 255)
    base[green] = np.clip(frame[green] * [1.92, 1.97, 1.14], 0, 255)
    return base


STARTS = {
    "lift": [
        {"red": list(cfg.opening_center_mm)},
        {"red": [215, -38]},
        {"red": [282, 42]},
        {"red": [215, 42]},
        {"red": [282, -38]},
    ],
    "stack": [
        OmegaConf.to_container(cfg.stack_centers_mm, resolve=True),
        {"red": [268, -40], "green": [232, 44]},
        {"red": [216, -38], "green": [284, 42]},
        {"red": [284, 42], "green": [216, -38]},
        {"red": [250, 45], "green": [250, -45]},
    ],
}


def reset_home(env, centers):
    st = env.station
    env.close()
    with chdir(Path.cwd()):
        scene, table, front = make_scene(st)
        tape = add_tape(scene)
        right = _add_follower(scene, st.layout, 0.0, st.arm.right_home_deg, st.arm.right_open_pct, st.arm)
        wrist = add_wrist_camera(scene, right, st.cameras)
    uv = course_map(st, cfg)

    def images(dual_arm=False):
        assert not dual_arm
        scene.update_render()
        frames = {}
        for name, camera in [("front", front), ("wrist", wrist)]:
            camera.take_picture()
            frames[name] = (camera.get_picture("Color")[:, :, :3].clip(0, 1) * 255).astype(np.uint8)
        frames["front"] = warp(frames["front"], uv)
        return {k: balance(f) for k, f in frames.items()}

    env.world = SimpleNamespace(scene=scene, table=table, right=right, images=images, tape=tape)
    for _ in range(env.config.arm_settle_steps):
        scene.step()
    env.drives = {"right": JointDrive(right, st.arm)}
    env._prepare_contacts()
    for color, coord in centers.items():
        block = Block(color, "box", (cfg.cube_edge_mm / 10,) * 3, tuple(cfg.cube_rgb[color]))
        entity = build_block(scene, block, np.array(coord) * 0.001, st.objects)
        body = entity.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        (shape,) = body.get_collision_shapes()
        env.cubes[color] = Cube(body, shape)
    cx, cy = cfg.opening_center_mm
    w, d = cfg.opening_width_depth_mm
    zone = np.array([[cx - d / 2, cy - w / 2], [cx + d / 2, cy + w / 2]]) * 0.001
    if not env._settle_start(zone, env.config.get("clearance_m", 0)):
        raise ValueError("Bad initial placement")
    if env.task == "stack":
        env.had_grasp = False
        env.stable_ticks = 0
        env.arm_links = set(right.links)
        env.pickup = PickupTracker(st.scene.physics_hz, env.measure()[0])
    else:
        env._reset_hold()
    env.steps = env.physics_ticks = 0
    env.done = False
    return env.observe()
