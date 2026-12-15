"""Home table, single right follower and fixed Lift and Stack placements."""

from contextlib import chdir
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import sapien
from omegaconf import OmegaConf

from so101.actuator.joints import JointDrive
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
    return scene, table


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
        scene, table = make_scene(st)
        tape = add_tape(scene)
        right = _add_follower(scene, st.layout, 0.0, st.arm.right_home_deg, st.arm.right_open_pct, st.arm)
    env.world = SimpleNamespace(scene=scene, table=table, right=right, tape=tape)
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
