"""Full-rate, pre-command BC observations and privileged training labels."""
from copy import deepcopy

import cv2
import numpy as np
import sapien
from omegaconf import OmegaConf

from so101.data import domain
from so101.data.supervision import project
from so101.expert.branches import EXPERTS, arm_phases
from so101.policy.observation import resize_views
from so101.simulator.setup import station_from

SIZE = (192, 144)


def episode_settings(config, arms, seed, nominal_joints, nominal_visuals, *, profile="sim2real"):
    """Use disjoint random streams from the scene's pose and specimen draws."""
    if profile == "course":
        nominal_visuals = True
    cfg = deepcopy(config)
    joints = np.random.default_rng([seed, 101])
    visual = np.random.default_rng([seed, 102])
    a = np.ones((len(arms), 5))
    b = np.zeros_like(a)
    span = domain.GAIN_RANGE[profile]
    if not nominal_joints and span:
        a = 1 + (joints.uniform(.98, 1.02, a.shape) - 1) * (span / .02)
        b = joints.uniform(-2, 2, b.shape) * (span / .02)
    for i, arm in enumerate(arms):
        key = arm + "_home_deg"
        home = np.array(config.setup.arm[key])
        reset = a[i] * home + b[i]
        if profile in domain.MOUNT_SCALE:
            # Keep the folded reset clear of the table. Calibration remains
            # unchanged on all subsequent observations, commands and labels.
            reset = np.clip(reset, home - 12., home + 12.)
        cfg.setup.arm[key] = reset.tolist()

    scene = cfg.setup.scene
    layout = cfg.setup.layout
    if not nominal_visuals:
        if profile == "legacy":
            cfg.reset_profile = "augmented"
            brightness, channel = (.8, 1.12), .05
            for key in ("ambient_rgb", "light_rgb"):
                scene[key] = (np.array(scene[key]) * visual.uniform(.75, 1.25)
                              * visual.uniform(.94, 1.06, 3)).tolist()
            scene.light_direction = (np.array(scene.light_direction)
                                     + visual.uniform(-.3, .3, 3)).tolist()
        else:
            cfg.reset_profile = "augmented_wide"
            brightness, channel = (.65, 1.3), .12
            if profile in domain.MOUNT_SCALE:
                scale = domain.MOUNT_SCALE[profile]
                brightness, channel = (1 - .35 * scale, 1 + .30 * scale), .12 * scale
            # Keep the original table and camera RNG positions across profiles.
            visual.random(11)
        for key in ("table_rgb", "tape_rgb"):
            rgb = np.array(layout[key]) * visual.uniform(*brightness) * visual.uniform(1-channel, 1+channel, 3)
            layout[key] = np.clip(rgb, 0, 1).tolist()
    offsets = {}
    for view in ["front", *(side + "_wrist" for side in arms)]:
        if profile == "legacy":
            distance, angle = (.008, 2.) if view == "front" else (.002, 1.5)
        else:
            distance, angle = (.015, 5.) if view == "front" else (.005, 10.)
            scale = domain.MOUNT_SCALE.get(profile, 1.)
            distance, angle = distance * scale, angle * scale
        xyz = np.zeros(3) if nominal_visuals else visual.uniform(-distance, distance, 3)
        rot = np.zeros(3) if nominal_visuals else visual.uniform(-angle, angle, 3)
        offsets[view] = [*xyz.tolist(), *rot.tolist()]
    return cfg, a, b, offsets


def mount(world, offsets):
    cameras = {}
    for name, values in offsets.items():
        cam = getattr(world, "wrist" if name == "right_wrist" else name)
        if any(values):
            matrix = np.eye(4)
            matrix[:3, :3] = cv2.Rodrigues(np.deg2rad(values[3:]))[0]
            matrix[:3, 3] = values[:3]
            cam.local_pose = cam.local_pose * sapien.Pose(matrix)
            # Local +X points down. A backward shift can expose the inside of
            # the fixed front housing beyond the usual 10 mm near plane.
            if name == "front" and values[0] < -.008:
                cam.set_near(.04)
        cameras[name] = cam
    return cameras


def report(q, a, b):
    u = q.copy()
    u[:, :5] = (q[:, :5] - b) / a
    return u


def initial_command(measured, targets, a, b):
    """The settled arm can be pushed beyond a reported limit by contact.
    Anchor slew to the nearest legal target without altering the observation.
    """
    lo, hi = targets.lower[:5], targets.upper[:5]
    previous = measured.copy()
    previous[:, :5] = np.clip(measured[:, :5], np.maximum(lo, a*lo+b), np.minimum(hi, a*hi+b))
    return previous


def feasible_command(proposed, previous, targets, a, b):
    """Intersect physical limits with the bounds and slew in reported coordinates."""
    low, high = targets.lower[:5], targets.upper[:5]
    rate = targets.slew[:5] * a
    lo = np.maximum(np.maximum(low, a * low + b), previous[:, :5] - rate)
    hi = np.minimum(np.minimum(high, a * high + b), previous[:, :5] + rate)
    if np.any(lo > hi):
        raise ValueError("No feasible command at the measured reset")
    q = proposed.copy()
    q[:, :5] = np.clip(q[:, :5], lo, hi)
    return q


def student_command(proposed, previous, targets, a, b):
    """Intersect physical limits with the absolute bounds in reported coordinates."""
    low, high = targets.lower[:5], targets.upper[:5]
    lo = np.maximum(low, a * low + b)
    hi = np.minimum(high, a * high + b)
    if np.any(lo > hi):
        raise ValueError("No feasible command at the measured reset")
    q = proposed.copy()
    q[:, :5] = np.clip(q[:, :5], lo, hi)
    return q


class CameraLabels:
    """Use the rendered camera poses, distortion and instance IDs for all views."""

    def __init__(self, env, cameras):
        self.world = env.world
        self.world.need_labels = True
        self.cameras = cameras
        c = env.station.cameras
        self.size = np.array([c.width_px, c.height_px])
        self.k = np.array([[c.fx_px, 0, c.cx_px], [0, c.fy_px, c.cy_px], [0, 0, 1.]])
        self.distortion = np.array(c.distortion)
        self.radius_px = c.front_edge_radius_px
        self.ids = [env.cubes[r].body.entity.per_scene_id for r in env.roles]
        # Nearest native pixel at each training pixel's center, including lens warp.
        x, y = [((np.arange(n)+.5)*s/n).astype(int) for n, s in zip(SIZE, self.size)]
        self.wrist = np.ix_(y, x)
        coords = np.rint(env.world.front_map[self.wrist]).astype(int)
        self.front = (coords[:, :, 1].clip(0, c.height_px-1),
                      coords[:, :, 0].clip(0, c.width_px-1))

    def read(self, centers):
        xy, counts, poses = [], [], []
        for name, cam in self.cameras.items():
            pose = cam.global_pose.to_transformation_matrix()
            poses.append(pose)
            extr = pose[:3, 3], pose[:3, :3]
            front = name == "front"
            k = self.k if front else cam.get_intrinsic_matrix().astype(float)
            distortion = self.distortion if front else None
            xy.append([project(p.astype(float), extr, k, distortion, self.size, self.radius_px) for p in centers])
            batch = getattr(self.world, "_batch", None)
            segmentation = (batch.host["Segmentation"][len(counts)].numpy() if batch is not None
                            else cam.get_picture("Segmentation"))
            instance = segmentation if segmentation.ndim == 2 else segmentation[:, :, 1]
            ids = instance[self.front if front else self.wrist]
            counts.append([np.count_nonzero(ids == obj) for obj in self.ids])
        xy = np.asarray(xy, np.float32)
        counts = np.asarray(counts, np.uint16)
        visible = (counts >= 3) & ((xy >= 0) & (xy < 1)).all(-1)
        return xy, counts, visible, poses


def record(env, base_config, targets, seed, nominal_joints, nominal_visuals, *, profile="sim2real"):
    nominal_joints = nominal_joints or profile in ("course", "visual_dr")
    nominal_visuals = nominal_visuals or profile == "course"
    cfg, a, b, offsets = episode_settings(base_config, env.arms, seed, nominal_joints, nominal_visuals, profile=profile)
    params = domain.configure(cfg, env.arms, seed, profile, not nominal_visuals)
    env.config = cfg
    env.station = station_from(cfg.setup)
    env.capture_images = False
    obs, reset = env.reset(seed=seed)
    cameras = mount(env.world, offsets)
    projection = CameraLabels(env, cameras)
    expert = EXPERTS[env.task](targets, binary_gripper=True)
    previous = np.stack([obs["state"][s+"_arm"] for s in env.arms])
    previous = initial_command(previous, targets, a, b)
    initial = report(previous, a, b)
    prev_close = [False] * len(env.arms)
    frames, rows = [], []
    limited = 0
    while not env.done:
        measured = np.stack([obs["state"][s+"_arm"] for s in env.arms])
        centers = np.stack([env.cubes[r].pose.p for r in env.roles])
        grasp = [[env.grasp(env.contacts(env.cubes[r]), s)[1] for r in env.roles] for s in env.arms]
        rgb = resize_views(env.world.capture(cameras), SIZE, tuple(cameras))
        noisy = domain.corrupt(rgb.transpose(0, 2, 3, 1), params["cameras"], seed, env.steps)
        frames.append(noisy.transpose(0, 3, 1, 2))
        xy, pixels, visible, pose = projection.read(centers)
        proposal = expert.act(env, previous.ravel()).reshape(-1, 6)
        q = feasible_command(proposal, previous, targets, a, b)
        limited += int(not np.array_equal(proposal, q))
        close = [expert.close_intents[s] for s in env.arms]
        feedback = report(measured, a, b)
        noise = domain.sensor_noise(params, env.steps, a.shape)
        feedback[:, :5] += noise
        physical = np.stack([env.drives[side].read(physical=True) for side in env.arms])
        rows.append({"states": feedback, "joint_noise": noise, "actions": report(q, a, b),
                         "physical_states": physical, "physical_actions": q, "close_intents": close,
                         "previous_close": prev_close, "phases": arm_phases(expert, env.arms),
                         "centers_m": centers, "grasp": grasp, "xy": xy, "visible": visible,
                         "visible_pixels": pixels, "camera_to_world": pose})
        obs, _, _, _, info = env.step(q.ravel())
        rows[-1]["executed_actions"] = np.asarray(
            info.get("executed_action", info["applied_action"]), np.float32
        ).reshape(-1, 6)
        if not np.array_equal(q.ravel(), info["applied_action"]):
            raise RuntimeError("Simulator clipped the physical target")
        previous, prev_close = q, close
    meta = {"seed": seed, "task": env.task, "prompt": env.prompt, "arms": env.arms, "views": list(cameras),
                "objects": env.roles, "steps": len(rows), "reason": info["reason"], "reset": reset,
                "expert_version": expert.version, "binary_gripper": True, "nominal_joints": bool(nominal_joints),
                "nominal_visuals": bool(nominal_visuals), "camera_offsets_m_rotvec_deg": offsets,
                "scene": OmegaConf.to_container(cfg.setup.scene, resolve=True),
                "table_rgb": env.station.layout.table_rgb, "tape_rgb": env.station.layout.tape_rgb,
                "home_deg": [list(cfg.setup.arm[s+"_home_deg"]) for s in env.arms], "limited_steps": limited}
    meta["domain"] = domain.manifest(cfg, params, a, b, offsets)
    arrays = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
    arrays.update(a=a, b=b, initial_command=initial)
    return meta, arrays, np.stack(frames)
