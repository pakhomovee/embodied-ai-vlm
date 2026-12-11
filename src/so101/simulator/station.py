"""Geometry shared by the task scene and the asset gallery."""

from pathlib import Path

import cv2
import numpy as np
import sapien

from .cameras import add_front_camera, add_wrist_camera
from .objects import build_tape
from .setup import default_station


def configure_scene(scene, settings):
    scene.set_timestep(1 / settings.physics_hz)
    scene.set_ambient_light(settings.ambient_rgb)
    scene.add_directional_light(settings.light_direction, settings.light_rgb, shadow=settings.shadows)


def _add_follower(scene, layout, lateral_center, angles, opening, settings):
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    arm = loader.load(str(Path(__file__).resolve().parents[3] / settings.urdf))
    # Bounds of base_so101_v2.stl after its base_link collision origin transform.
    # Align the shell's rear face with x=0 and its underside with z=0.
    arm.set_root_pose(sapien.Pose([layout.root_forward_m, lateral_center, layout.root_height_m]))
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


def build_table(scene, layout):
    builder = scene.create_actor_builder()
    outside = layout.tape_width_m + layout.beyond_divider_m
    half_depth = layout.table_depth_m / 2
    half_width = (layout.working_width_m + outside) / 2
    half_thickness = layout.table_thickness_m / 2
    center = sapien.Pose([half_depth, (layout.working_width_m - outside) / 2, -half_thickness])
    half = [half_depth, half_width, half_thickness]
    builder.add_box_visual(center, half, layout.table_rgb)
    builder.add_box_collision(center, half)
    return builder.build_static(name="Tabletop")


def build_followers(scene, layout, settings=None):
    if settings is None:
        settings = default_station().arm
    center = layout.mount_edge_margin_m + layout.mount_width_m / 2
    right = _add_follower(scene, layout, center, settings.right_home_deg, settings.right_open_pct, settings)
    left = _add_follower(scene, layout, layout.working_width_m - center,
                         settings.left_home_deg, settings.left_open_pct, settings)
    return right, left


class TabletopScene:
    """Mounted followers and synchronized RGB cameras on the course tabletop."""

    def __init__(self, station, arm_settle_steps):
        self.scene = sapien.Scene()
        configure_scene(self.scene, station.scene)

        self.table = build_table(self.scene, station.layout)
        self.tape = build_tape(self.scene, station.layout)
        self.right, self.left = build_followers(self.scene, station.layout, station.arm)
        self.left_wrist = add_wrist_camera(self.scene, self.left, station.cameras)
        self.wrist = add_wrist_camera(self.scene, self.right, station.cameras)
        self.front, self.front_map = add_front_camera(self.scene, station)

        # Let both mounted arms settle into their drive targets before spawning the cube.
        for _ in range(arm_settle_steps):
            self.scene.step()

    def images(self, dual_arm=False):
        """Capture every requested RGB image at the same physics state."""
        self.scene.update_render()
        result = {}
        cameras = {"front": self.front}
        if dual_arm:
            cameras.update(left_wrist=self.left_wrist, right_wrist=self.wrist)
        else:
            cameras["wrist"] = self.wrist
        for role, camera in cameras.items():
            camera.take_picture()
            color = camera.get_picture("Color")[:, :, :3]
            image = (color.clip(0, 1) * 255).astype(np.uint8)
            if role == "front":
                image = cv2.remap(image, self.front_map, None, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
            result[role] = image
        return result
