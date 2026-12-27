"""One home SO-101. Public positions are mm, actions are five degrees and jaw %."""

import json
from collections import deque
from contextlib import chdir
from pathlib import Path

import cv2 as cv
import numpy as np
import sapien
from omegaconf import OmegaConf

from so101.actuator.ta import jaw_range

from . import home_materials as surfaces
from .home_contact import rounded_block
from .home_optics import wrist_rgb
from .home_stream import CameraStream, WristStream
from .sensor import _occlusion
from .setup import default_station
from .station import _add_follower
from .wrist import OPTICAL

ROOT = Path(__file__).resolve().parents[3]
CONFIG = json.loads((ROOT / "configs/home_copy.json").read_text())
PHYSICAL = {
    **json.loads((ROOT / "configs/home_copy_baseline.json").read_text()),
    **json.loads((ROOT / "configs/home_copy_servo.json").read_text()),
}
REFINED = {
    **PHYSICAL,
    **json.loads((ROOT / "configs/home_copy_refined.json").read_text()),
}
PHOTOMETRIC = {
    **REFINED,
    **json.loads((ROOT / "configs/home_copy_photometric.json").read_text()),
}
PILOT = {
    **PHOTOMETRIC,
    **json.loads((ROOT / "configs/home_copy_phone.json").read_text()),
}
WRIST_MOUNT = json.loads((ROOT / "configs/mt01_home_wrist.json").read_text())[
    "gripper_from_opencv_camera_mm"
]
START = [-3.6, -78.6, 91.65, 59.87, 3.91, 25.69]
# Offline inspection preset, in the simulator's joint convention.
INSPECT = [-11.2, -93.66, 96.56, 24.74, -90, 47]
INSPECT_TALL = [-11.2, -98.66, 96.56, 19.74, -90, 47]
EDGE = 29.0
COPY = (235, 0)
MODEL = (370, 0)
SUPPLY = [(x, y) for y in (155, 95, -95, -155) for x in (185, 255)]


def bonus(pole=("red", "green", "blue", "yellow"), *, columns=None):
    """Reference columns run chair-left to chair-right, bottom first."""
    if columns is None:
        columns = [pole]
    colors = ["green", "red", "yellow", "blue", "red", "green", "blue", "yellow"]
    return [(c, x, y, 0) for c, (x, y) in zip(colors, SUPPLY, strict=True)] + [
        (color, MODEL[0], ((len(columns) - 1) / 2 - col) * EDGE, level)
        for col, stack in enumerate(columns)
        for level, color in enumerate(stack)
    ]


def phone_pose(data=CONFIG, intrinsics=None):
    xy = np.array(data["marks_xy_mm"], float)
    xyz = np.column_stack((xy, np.zeros(len(xy))))
    k = np.array(
        data.get("phone_K", CONFIG["phone_K"]) if intrinsics is None else intrinsics,
        float,
    )
    ok, r, t = cv.solvePnP(xyz, np.array(data["marks_uv"], float), k, None)
    if not ok:
        raise ValueError("Could not register overhead camera")
    pose = np.eye(4)
    pose[:3, :3] = cv.Rodrigues(r)[0].T
    pose[:3, 3] = -pose[:3, :3] @ t.ravel()
    return pose


def optical_pose(matrix):
    out = matrix.copy()
    out[:3, :3] = matrix[:3, :3] @ OPTICAL.T
    out[:3, 3] *= 0.001
    return sapien.Pose(out)


def intrinsics(camera, k, near):
    camera.set_perspective_parameters(
        near, 4.0, k[0][0], k[1][1], k[0][2] + 0.5, k[1][2] + 0.5, 0
    )


def look_at(eye, target):
    forward = np.subtract(target, eye)
    forward /= np.linalg.norm(forward)
    left = np.cross([0, 0, 1], forward)
    left /= np.linalg.norm(left)
    pose = np.eye(4)
    pose[:3, :3] = np.column_stack((forward, left, np.cross(forward, left)))
    pose[:3, 3] = eye
    return sapien.Pose(pose)


def drive_features(q):
    """Bounded pose features of a sent target, in follower units."""
    p, s, e, w, r, g = q
    return np.clip(
        [
            1,
            p / 45,
            s / 60,
            e / 60,
            (w - 60) / 30,
            r / 45,
            np.clip((23 - g) / 10, 0, 1),
            np.sin(np.radians(s + e + w)),
        ],
        -2,
        2,
    )


class HomeCopy:
    hz = 240

    def __init__(
        self,
        blocks=None,
        start=START,
        *,
        pilot=None,
        config=CONFIG,
        visuals=True,
        yaw_deg=None,
        timed_wrist=False,
        timed_phone=False,
    ):
        if timed_wrist and (not visuals or "wrist_lag_s" not in config):
            raise ValueError("timed_wrist needs visuals and a profile with wrist_lag_s")
        if timed_phone and (not visuals or "phone_lag_s" not in config):
            raise ValueError("timed_phone needs visuals and a profile with phone_lag_s")
        self._phone_stream = None
        self._wrist_stream = None
        self.cfg = config
        self.wrist_mount = np.asarray(
            config.get("gripper_from_opencv_camera_mm", WRIST_MOUNT)
        )
        # SAPIEN can change cwd during macOS renderer initialization.
        with chdir(Path.cwd()):
            self.scene = scene = sapien.Scene()
        scene.set_timestep(1 / self.hz)
        st = default_station()
        settings = OmegaConf.create(OmegaConf.to_container(st.arm, resolve=True))
        settings.ta = {
            "right": {
                "optical_rotvec_deg": [0, 0, 0],
                "joint_delta_deg": config["joint_delta_deg"],
                "span_ticks": config["span_ticks"],
                "lower_pct": 0.0,
                "clip_fingers": True,
                "fixed_tip_patch": True,
            }
        }
        if config.get("pad_stiffness"):
            settings.ta.right.flex_stiffness = config["pad_stiffness"]
        if "pad_patch_mm" in config:
            settings.ta.right.pad_patch_mm = config["pad_patch_mm"]
        settings.stiffness, settings.damping, settings.force_limit = config["arm_drive"]
        settings.gripper_drive = dict(
            zip(("stiffness", "damping", "force_limit"), config["jaw_drive"])
        )
        settings.jaw_material = dict(
            zip(
                ("static_friction", "dynamic_friction", "restitution"),
                config["jaw_contact"],
            )
        )
        settings.simulation_travel_deg = {"shoulder_lift": [6, 0]}
        thickness = st.layout.table_thickness_m
        b = scene.create_actor_builder()
        pos = sapien.Pose([0.3, 0, -thickness / 2])
        size = [0.3, 0.4, thickness / 2]
        b.add_box_collision(
            pos, size, material=scene.create_physical_material(*config["table_contact"])
        )
        b.add_box_visual(pos, size, [0.69, 0.64, 0.59])
        table = b.build_static(name="laminate")
        wall = scene.create_actor_builder()
        wall.add_box_collision(sapien.Pose([0.616, 0, 0.26]), [0.01, 1.5, 1.0])
        wall.build_static(name="rear wall")
        self.arm = arm = _add_follower(
            scene, st.layout, 0.0, start[:5], start[5], settings, detailed=visuals
        )
        self.joints = js = arm.get_active_joints()[:6]
        if config.get("pad_stiffness"):
            from .fingers import FLEX_JOINT

            (pad,) = arm.get_active_joints()[6:]
            assert pad.name == FLEX_JOINT
            pad.set_limits([[0.0, config["pad_travel_m"]]])
        assert [j.name for j in js] == [*settings.joints, settings.gripper_joint]
        self.bounds = np.array([j.get_limits()[0] for j in js])
        lo, hi, _ = jaw_range(settings, "right", *self.bounds[-1])
        shift = np.deg2rad(config.get("jaw_zero_deg", 0.0))
        lo += shift
        hi += shift
        self.zero = np.r_[np.deg2rad(config["joint_delta_deg"]), lo]
        self.scale = np.r_[np.full(5, np.pi / 180), (hi - lo) / 100]
        self.pending = deque()
        self.tick = 0
        self.servo = None
        if "servo" in config:
            from .home_servo import HomeServo

            self.servo = HomeServo(self, config["servo"])
        self.place_arm(start)
        self.cubes = []
        wood = scene.create_physical_material(*config["wood_contact"])
        for i, (color, x, y, level) in enumerate(bonus() if blocks is None else blocks):
            theta = 0 if yaw_deg is None else np.deg2rad(yaw_deg[i]) / 2
            cube_pose = sapien.Pose(
                np.array([x, y, (level + 0.5) * EDGE + 0.02]) * 0.001,
                [np.cos(theta), 0, 0, np.sin(theta)],
            )
            name = f"{color}_{i}"
            if config.get("rounding_mm"):
                cube = rounded_block(
                    scene,
                    name,
                    cube_pose,
                    wood,
                    config["cube_density"],
                    EDGE / 2,
                    config["rounding_mm"],
                )
            else:
                b = scene.create_actor_builder()
                b.initial_pose = cube_pose
                b.add_box_collision(
                    half_size=[EDGE * 0.0005] * 3,
                    material=wood,
                    density=config["cube_density"],
                )
                cube = b.build(name=name)
            if visuals:
                body = sapien.render.RenderBodyComponent()
                body.attach(surfaces.block_mesh(color, EDGE * 0.0005))
                cube.add_component(body)
            self.cubes.append(cube)
        for obj in [
            *arm.links,
            *scene.physx_system.rigid_dynamic_components,
            *scene.physx_system.rigid_static_components,
        ]:
            for shape in obj.get_collision_shapes():
                shape.contact_offset = 0.00045
        if visuals:
            surfaces.surroundings(scene, table)
            surfaces.dress(scene, arm, st.cameras.rig)
            self._cameras(pilot or config)
            if timed_phone:
                self._phone_stream = CameraStream(
                    self.hz, config["phone_lag_s"], "phone"
                )
                self._phone_stream.reset(self.tick, self.render)
            if timed_wrist:
                self._wrist_stream = WristStream(self.hz, config["wrist_lag_s"])
                self._wrist_stream.reset(self.tick, self.render)

    def _cameras(self, data):
        scene, cfg = self.scene, self.cfg
        scene.set_ambient_light(cfg["ambient"])
        self.key = scene.add_directional_light(
            cfg["direction"],
            cfg["key"],
            shadow=True,
            position=[0.24, 0, 0.1],
            shadow_scale=0.55,
            shadow_near=-1,
            shadow_far=1,
            shadow_map_size=2048,
        )
        scene.add_directional_light([-0.6, -0.5, -1], [0.28] * 3)
        # Vulkan pipelines can cache the shadow flag after the first capture.
        # Switch power between two permanently configured lights instead.
        self._unshadowed = scene.add_directional_light(
            cfg["direction"], [0.0] * 3, shadow=False
        )
        phone = scene.add_camera("phone", 1280, 720, 1.0, 0.01, 4.0)
        phone.entity.pose = optical_pose(phone_pose(data, cfg["phone_K"]))
        intrinsics(phone, cfg["phone_K"], 0.01)
        holder = next(l.entity for l in self.arm.links if l.name == "gripper_link")
        wrist = scene.add_mounted_camera(
            "wrist",
            holder,
            optical_pose(self.wrist_mount),
            640,
            480,
            1.0,
            0.018,
            4.0,
        )
        k = np.array(cfg["wrist_K"])
        intrinsics(wrist, k, 0.018)
        pixels = np.indices((480, 640), np.float32)[::-1].transpose(1, 2, 0).copy()
        self.warp = cv.undistortPoints(
            pixels.reshape(-1, 1, 2), k, np.array(cfg["wrist_D"]), P=k
        ).reshape(480, 640, 2)
        overview = scene.add_camera("overview", 1280, 850, 0.82, 0.01, 4.0)
        overview.entity.pose = look_at([-0.17, -0.55, 0.47], [0.16, 0, 0.092])
        self.views = {"phone": phone, "wrist": wrist, "overview": overview}

    def _drive(self, q):
        for joint, angle in zip(self.joints, q, strict=True):
            joint.set_drive_target(angle)

    def angles(self, q):
        a = np.asarray(q, float)
        if a.shape != (6,) or not np.isfinite(a).all():
            raise ValueError("Expected five angles and one jaw percentage")
        return (a * self.scale + self.zero).clip(*self.bounds.T)

    def place_arm(self, q):
        """For initialization or measured-pose imaging only."""
        pose = self.angles(q)
        self.arm.set_qpos(np.pad(pose, (0, self.arm.dof - 6)))
        self.arm.set_qvel(np.zeros(self.arm.dof))
        self._drive(pose)
        self.pending.clear()
        if self.servo is not None:
            self.servo.reset(pose)
        if self._phone_stream is not None:
            self._phone_stream.reset(self.tick, self.render)
        if self._wrist_stream is not None:
            self._wrist_stream.reset(self.tick, self.render)

    @property
    def state(self):
        return (self.arm.get_qpos()[:6] - self.zero) / self.scale

    def step(self, action=None, ticks=1):
        if action is not None and self.servo is not None:
            if self.servo.encoder_ranges is not None:
                action = self.servo.encoder_targets(action, self.servo.encoder_ranges)
            self.servo.send(self.angles(action))
        elif action is not None:
            if "drive_weights" in self.cfg:
                action = np.array(action, dtype=float, copy=True)
                self.angles(action)
                offset = drive_features(action) @ self.cfg["drive_weights"]
                action[1:5] += np.clip(offset, -2, 2)
            self.pending.append(
                (self.tick + round(self.cfg["delay_s"] * self.hz), self.angles(action))
            )
        for _ in range(ticks):
            while self.pending and self.pending[0][0] <= self.tick:
                self._drive(self.pending.popleft()[1])
            if self.servo is not None:
                self._drive(self.servo.advance())
            self.scene.step()
            self.tick += 1
            if self._phone_stream is not None:
                self._phone_stream.advance(self.tick, self.render)
            if self._wrist_stream is not None:
                self._wrist_stream.advance(self.tick, self.render)
        return self.state

    def _capture(self, view, samples, *, wrist_light=None):
        """Return linear radiance, depth in metres and optional unshadowed RGB.

        The calibrated wrist pipeline instead expects display RGB for both captures.
        """
        if samples < 1:
            raise ValueError("At least one light sample is required")
        camera = self.views[view]
        pose = self.key.entity_pose
        clear_pose = self._unshadowed.entity_pose
        power = self.key.color.copy()
        direction = np.array((wrist_light or self.cfg)["direction"])

        def set_direction(light, d):
            light.entity_pose = sapien.Pose(
                pose.p, sapien.math.shortest_rotation([1, 0, 0], d)
            )

        def capture():
            self.scene.update_render()
            camera.take_picture()
            return camera.get_picture("Color")[:, :, :3].clip(0, 1)

        clear = None
        total = 0.0
        try:
            for i in range(samples):
                if samples > 1:
                    angle = i * 2.399963
                    radius = 0.32 * np.sqrt((i + 0.5) / samples)
                    d = direction + radius * np.array([np.cos(angle), np.sin(angle), 0])
                    set_direction(self.key, d)
                elif wrist_light:
                    set_direction(self.key, direction)
                frame = capture()
                total += frame if wrist_light and samples == 1 else frame**2.2
            depth = -camera.get_picture("Position")[:, :, 2].copy()
            if samples > 1 or wrist_light:
                self.key.color = [0.0] * 3
                set_direction(self._unshadowed, direction)
                self._unshadowed.color = power
                clear = capture()
        finally:
            if samples > 1 or wrist_light:
                self.key.entity_pose = pose
                self.key.color = power
                self._unshadowed.entity_pose = clear_pose
                self._unshadowed.color = [0.0] * 3
        total /= samples
        if wrist_light and samples > 1:
            total **= 1 / 2.2
        return total, depth, clear

    def render(self, view="phone", samples=1):
        """RGB uint8. Integrate a finite ceiling light for high quality stills."""
        light = self.cfg.get("wrist_light") if view == "wrist" else None
        image, depth, clear = self._capture(view, samples, wrist_light=light)
        if light:
            return wrist_rgb(image, clear, depth, self.warp, light)
        linear = image
        if samples > 1:
            clear = clear**2.2
            # Blur only the lighting ratio. Preserve crisp printed edges and decals.
            ratio = ((linear.sum(2) + 0.004) / (clear.sum(2) + 0.004)).clip(0.15, 1.3)
            sigma = 10 if view == "wrist" else 3.2
            soft = cv.GaussianBlur(ratio, (0, 0), sigma)
            linear *= ((soft / ratio) ** 0.8)[:, :, None]
        rgb = linear ** (1 / 2.2)
        rgb *= (1 - 0.026 * _occlusion(depth))[:, :, None]
        if view == "wrist":
            rgb = cv.remap(
                rgb, self.warp, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
            )
            rgb = (rgb - 0.15) * np.float32([1.13, 1.19, 1.245])
        elif view == "phone":
            y, x = np.ogrid[-0.5:0.5:720j, -0.5:0.5:1280j]
            rgb *= (
                0.982
                - 0.11 * x
                - 0.08 * y * y
                + 0.11 * np.exp(-((x + 0.21) ** 2 + y * y) * 12)
            )[:, :, None]
        return (cv.GaussianBlur(rgb, (5, 5), 0.72).clip(0, 1) * 255).astype(np.uint8)

    def read_phone(self, samples=1):
        """Return unmasked RGB and exposure time, or (None, None) during warmup."""
        if self._phone_stream is None:
            return self.render("phone", samples), self.tick / self.hz
        if samples != 1:
            raise ValueError("timed_phone captures single-sample frames only")
        return self._phone_stream.read()

    def read_wrist(self, samples=1):
        """Return (RGB, exposure time in seconds), or (None, None) during warmup."""
        if self._wrist_stream is None:
            return self.render("wrist", samples), self.tick / self.hz
        if samples != 1:
            raise ValueError("timed_wrist captures single-sample frames only")
        return self._wrist_stream.read()

    def observe(self, *, hide_model=True, samples=1):
        """Mask the reference. Timed views have exposure timestamps and warm up as None."""
        if self._wrist_stream is not None and samples != 1:
            raise ValueError("timed_wrist captures single-sample frames only")
        phone, phone_t = self.read_phone(samples)
        if hide_model and phone is not None:
            # Envelope of a 130 mm build, up to 8 cubes high, including parallax.
            transform = np.linalg.inv(
                self.views["phone"].entity.pose.to_transformation_matrix()
            )
            corners = np.array(
                [
                    [x, y, z, 1]
                    for x in (0.343, 0.401)
                    for y in (-0.08, 0.08)
                    for z in (0, 0.235)
                ]
            )
            xy = (
                corners
                @ transform.T
                @ np.vstack((OPTICAL, np.zeros(3)))
                @ np.array(self.cfg["phone_K"]).T
            )
            pixels = xy[:, :2] / xy[:, 2:]
            lo, hi = (
                np.floor(pixels.min(0)).astype(int),
                np.ceil(pixels.max(0)).astype(int),
            )
            cv.rectangle(phone, lo, hi, (0, 0, 0), -1)
        wrist, exposure = self.read_wrist(samples)
        return {
            "phone": phone,
            "wrist": wrist,
            **({"phone_t": phone_t} if self._phone_stream is not None else {}),
            **({"wrist_t": exposure} if self._wrist_stream is not None else {}),
            "state": self.state,
            "t": self.tick / self.hz,
        }
