"""Geometry shared by the task scene and the asset gallery."""

from copy import copy
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import sapien

from .cameras import add_front_camera, add_wrist_camera
from .objects import build_tape
from .setup import default_station


def configure_scene(scene, settings, domain=None):
    scene.set_timestep(1 / settings.physics_hz)
    scene.set_ambient_light(settings.ambient_rgb)
    light = (domain or {}).get("light")
    fill = light["fill"] if light else 0.
    color = np.asarray(settings.light_rgb)
    scene.add_directional_light(settings.light_direction, color*(1-fill), shadow=settings.shadows,
                                shadow_scale=light["shadow_scale"] if light else 10.)
    if fill:
        scene.add_directional_light(np.asarray(settings.light_direction) + light["spread"],
                                    color*fill, shadow=False)


def _left_camera(builder):
    """Move the optical center and board across the gripper, retaining the course contact model."""
    links = {link.name: link for link in builder.link_builders}
    joint = links["camera_link"].joint_record
    # Half-turn about gripper Z takes -Y to +Y and keeps the camera aimed inward.
    joint.pose_in_parent = sapien.Pose(q=[0, 0, 0, 1]) * joint.pose_in_parent
    # Aim at the pinch area on approach. Camera X points forward, Y left, Z up.
    aim = np.eye(4)
    aim[:3, :3] = cv2.Rodrigues(np.deg2rad([0., 18., -13.]))[0]
    joint.pose_in_parent = joint.pose_in_parent * joint.pose_in_child.inv() * sapien.Pose(aim) * joint.pose_in_child
    # The printed carrier and fixed jaw share one mesh. Reflect only the visual
    # in Y to keep the jaw on the correct side of the moving finger.
    for record in links["gripper_link"].visual_records:
        if "Wrist_Cam_Mount" in record.filename:
            record.scale = np.asarray(record.scale) * [1, -1, 1]
            record.pose = sapien.Pose(record.pose.p * [1, -1, 1], record.pose.q)


@lru_cache(maxsize=2)
def _collision_template(path, left_mount):
    """Parse the follower once per worker. Keep no live simulation in the cache."""
    scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    builder = loader.load_file_as_articulation_builder(path)
    if left_mount:
        _left_camera(builder)
    for link in builder.link_builders:
        link.visual_records.clear()
    return builder.set_scene(None)


def _add_follower(scene, layout, lateral_center, angles, opening, settings, *, physics_only=False, side="right"):
    path = str(Path(__file__).resolve().parents[3] / settings.urdf)
    left_mount = settings.get("domain", {}).get("wrist_mount") == "left"
    if physics_only:
        arm = copy(_collision_template(path, left_mount)).set_scene(scene).build()
    else:
        loader = scene.create_urdf_loader()
        loader.fix_root_link = True
        material = settings.get("domain", {}).get("robot")
        if material or left_mount:
            builder = loader.load_file_as_articulation_builder(path)
            if left_mount:
                _left_camera(builder)
            for link in builder.link_builders:
                for visual in link.visual_records:
                    if not material or visual.material is None:
                        continue
                    rgb = np.array(visual.material.base_color[:3]) * material["color"]
                    visual.material = sapien.render.RenderMaterial(
                        base_color=[*np.clip(rgb, 0, 1), 1.],
                        roughness=material["roughness"], specular=material["specular"])
            arm = builder.build()
        else:
            arm = loader.load(path)
    # Bounds of base_so101_v2.stl after its base_link collision origin transform.
    # Align the shell's rear face with x=0 and its underside with z=0.
    dx, dy = settings.get("domain", {}).get("mount_xy_m", {}).get(side, (0., 0.))
    arm.set_root_pose(sapien.Pose([layout.root_forward_m+dx, lateral_center+dy, layout.root_height_m]))
    home = dict(zip(settings.joints, np.deg2rad(angles), strict=True))
    targets = []
    for joint in arm.get_active_joints():
        drive = settings
        if joint.name == settings.gripper_joint:
            drive = settings.get("gripper_drive", settings)
            lower, upper = joint.get_limits()[0]
            target = lower + (upper - lower) * opening / 100
        else:
            target = home[joint.name]
            if settings.get("domain", {}).get("profile") in ("sim2real", "stress"):
                # Larger gain/bias draws can push the nominal elbow beyond its stop.
                target = np.clip(target, *joint.get_limits()[0])
        targets.append(target)
        joint.set_drive_properties(drive.stiffness, drive.damping, force_limit=drive.force_limit)
        joint.set_drive_target(target)
    if "jaw_material" in settings:
        material = scene.create_physical_material(**settings.jaw_material)
        for link in arm.links:
            if link.name in ("gripper_link", "moving_jaw_so101_v1_link"):
                for shape in link.get_collision_shapes():
                    shape.physical_material = material
    arm.set_qpos(targets)
    return arm


def build_table(scene, layout, *, physics_only=False, domain=None):
    builder = scene.create_actor_builder()
    outside = layout.tape_width_m + layout.beyond_divider_m
    half_depth = layout.table_depth_m / 2
    half_width = (layout.working_width_m + outside) / 2
    half_thickness = layout.table_thickness_m / 2
    center = sapien.Pose([half_depth, (layout.working_width_m - outside) / 2, -half_thickness])
    half = [half_depth, half_width, half_thickness]
    if not physics_only:
        color = layout.table_rgb
        if domain and domain.get("table"):
            color = sapien.render.RenderMaterial(base_color=[*color, 1.], **domain["table"])
        builder.add_box_visual(center, half, color)
    contact = None
    if domain and domain.get("table_friction"):
        base = sapien.physx.get_default_material()
        scale = domain["table_friction"]
        contact = scene.create_physical_material(base.static_friction * scale,
                                                 base.dynamic_friction * scale, base.restitution)
    builder.add_box_collision(center, half, material=contact)
    return builder.build_static(name="Tabletop")


def build_followers(scene, layout, settings=None, *, physics_only=False):
    if settings is None:
        settings = default_station().arm
    center = layout.mount_edge_margin_m + layout.mount_width_m / 2
    right = _add_follower(scene, layout, center, settings.right_home_deg, settings.right_open_pct, settings,
                          physics_only=physics_only)
    left = _add_follower(scene, layout, layout.working_width_m - center,
                         settings.left_home_deg, settings.left_open_pct, settings, physics_only=physics_only, side="left")
    return right, left


class TabletopScene:
    """Mounted followers and synchronized RGB cameras on the course tabletop."""

    def __init__(self, station, arm_settle_steps, *, physics_only=False):
        self.physics_only = physics_only
        domain = station.arm.get("domain", {})
        if physics_only:
            self.scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
            self.scene.set_timestep(1 / station.scene.physics_hz)
        else:
            self.scene = sapien.Scene()
            configure_scene(self.scene, station.scene, domain)

        self.table = build_table(self.scene, station.layout, physics_only=physics_only, domain=domain)
        if not physics_only:
            self.tape = build_tape(self.scene, station.layout)
        self.right, self.left = build_followers(self.scene, station.layout, station.arm,
                                                physics_only=physics_only)
        if not physics_only:
            self.left_wrist = add_wrist_camera(self.scene, self.left, station.cameras)
            self.wrist = add_wrist_camera(self.scene, self.right, station.cameras)
            self.front, self.front_map = add_front_camera(self.scene, station)

        # Let both mounted arms settle into their drive targets before spawning the cube.
        for _ in range(arm_settle_steps):
            self.scene.step()

    def images(self, dual_arm=False):
        """Capture every requested RGB image at the same physics state."""
        cameras = {"front": self.front}
        if dual_arm:
            cameras.update(left_wrist=self.left_wrist, right_wrist=self.wrist)
        else:
            cameras["wrist"] = self.wrist
        return self.capture(cameras)

    def capture(self, cameras):
        """Submit all views before readback. Scale contiguous RGBA before dropping alpha."""
        self.scene.update_render()
        for camera in cameras.values():
            camera.take_picture()
        result = {}
        for role, camera in cameras.items():
            rgba = camera.get_picture("Color")
            np.clip(rgba, 0, 1, out=rgba)
            rgba *= 255
            image = cv2.cvtColor(rgba.astype(np.uint8), cv2.COLOR_RGBA2RGB)
            if role == "front":
                image = cv2.remap(image, self.front_map, None, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
            result[role] = image
        return result
