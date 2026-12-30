"""Geometry shared by the task scene and the asset gallery."""

from copy import copy
from functools import lru_cache
from pathlib import Path
import os

import cv2
import numpy as np
import sapien

from so101.actuator.ta import jaw_range, joint_offsets_deg, root_offset_m

from .wrist import focus_by_depth, near_focus, ta_mount_pose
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
                                shadow_scale=light["shadow_scale"] if light else settings.get("shadow_scale", 10.))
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


def _sections(entity, link, record, axis, cuts):
    """Approximate a stepped finger with local convex hulls in the link frame."""
    visual = entity.find_component_by_type(sapien.render.RenderBodyComponent)
    mesh, = [s for s in visual.render_shapes if Path(s.filename).name == Path(record.filename).name]
    transform = mesh.local_pose.to_transformation_matrix()
    vertices = np.vstack([part.vertices for part in mesh.parts]) * mesh.scale
    points = np.einsum("ij,kj->ik", vertices, transform[:3, :3]) + transform[:3, 3]
    if not np.isfinite(points).all():
        raise ValueError("Non-finite jaw geometry")
    sections = np.digitize(points[:, axis], cuts)
    for i in range(len(cuts) + 1):
        subset = points[sections == i]
        yield link.index, subset * 1000, record.material, link.collision_groups


def _ta_builder(loader, path, calibration, *, visuals=True):
    """Apply the TA carrier transform once and replace both jaw hulls."""
    builder = loader.load_file_as_articulation_builder(path)
    jaw = next(link for link in builder.link_builders if link.name == "gripper_link")
    filename = "Wrist_Cam_Mount_32x32_UVC_Module_SO101.stl"
    joint = next(b for b in builder.link_builders if b.name == "camera_link").joint_record
    pose = (joint.pose_in_parent * joint.pose_in_child.inv()).to_transformation_matrix()
    pose[:3, 3], pose[:3, :3] = ta_mount_pose(pose[:3, 3], pose[:3, :3], calibration)
    joint.pose_in_parent = sapien.Pose(pose) * joint.pose_in_child
    # The mount and fixed finger share a mesh. Reflect across the gripper's
    # XZ plane, keeping the fixed finger opposite the moving jaw. The split
    # collision hulls below are built from the same reflected vertices.
    if visuals:
        carrier, = [v for v in jaw.visual_records if Path(v.filename).name == filename]
        carrier.scale = np.asarray(carrier.scale) * [1, -1, 1]
        carrier.pose = sapien.Pose(carrier.pose.p * [1, -1, 1], carrier.pose.q)
    moving = next(b for b in builder.link_builders if b.name == "moving_jaw_so101_v1_link")
    moving_collision, = moving.collision_records
    moving.collision_records.remove(moving_collision)
    original, = [r for r in jaw.collision_records if Path(r.filename).name == filename]
    jaw.collision_records.remove(original)
    return builder, [(jaw, original, 2, [-.039]), (moving, moving_collision, 1, [-.069, -.027])]


def _jaw_sections(entities, jaws):
    return tuple(section for link, record, axis, cuts in jaws
                 for section in _sections(entities[link.index], link, record, axis, cuts))


def _build_calibrated(scene, entities, sections):
    for index, vertices, material, groups in sections:
        component = entities[index].find_component_by_type(sapien.physx.PhysxArticulationLinkComponent)
        shape = sapien.physx.PhysxCollisionShapeConvexMesh(vertices, [.001] * 3, material)
        shape.set_collision_groups(groups)
        component.attach(shape)
    for entity in entities:
        scene.add_entity(entity)
    return component.articulation


@lru_cache(maxsize=4)
def _ta_collision_template(path, aim):
    """Extract the same mesh vertices as the renderer once per arm per worker."""
    scene = sapien.Scene([sapien.physx.PhysxCpuSystem()])
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    cache = os.getenv("SO101_CPU_MESH")
    if cache:
        path = str(Path(cache)/"physics.urdf")
        builder, jaws = _ta_builder(loader, path, {"optical_rotvec_deg": aim}, visuals=False)
        with np.load(Path(cache)/"jaws.npz") as parts:
            vertices = iter(parts[k] for k in parts.files)
            sections = tuple((link.index, next(vertices), record.material, link.collision_groups)
                             for link, record, _, cuts in jaws for _ in range(len(cuts)+1))
        return builder.set_scene(None), sections
    builder, jaws = _ta_builder(loader, path, {"optical_rotvec_deg": aim})
    sections = _jaw_sections(builder.build_entities(), jaws)
    for link in builder.link_builders:
        link.visual_records.clear()
    return builder.set_scene(None), sections


def _add_follower(scene, layout, lateral_center, angles, opening, settings, *, physics_only=False, side="right"):
    path = str(Path(__file__).resolve().parents[3] / settings.urdf)
    left_mount = settings.get("domain", {}).get("wrist_mount") == "left"
    calibration = settings.get("ta", {}).get(side)
    if physics_only and calibration is not None:
        template, sections = _ta_collision_template(path, tuple(calibration["optical_rotvec_deg"]))
        arm = _build_calibrated(scene, copy(template).set_scene(scene).build_entities(), sections)
    elif physics_only:
        arm = copy(_collision_template(path, left_mount)).set_scene(scene).build()
    else:
        loader = scene.create_urdf_loader()
        loader.fix_root_link = True
        material = settings.get("domain", {}).get("robot")
        if material or left_mount or calibration is not None:
            if calibration is not None:
                builder, jaws = _ta_builder(loader, path, calibration)
            else:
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
            if calibration is not None:
                entities = builder.build_entities()
                arm = _build_calibrated(scene, entities, _jaw_sections(entities, jaws))
            else:
                arm = builder.build()
        else:
            arm = loader.load(path)
    # Bounds of base_so101_v2.stl after its base_link collision origin transform.
    # Align the shell's rear face with x=0 and its underside with z=0.
    dx, dy = settings.get("domain", {}).get("mount_xy_m", {}).get(side, (0., 0.))
    origin = np.array([layout.root_forward_m+dx, lateral_center+dy, layout.root_height_m])
    arm.set_root_pose(sapien.Pose(origin + root_offset_m(settings, side)))
    home_angles = np.asarray(angles) + joint_offsets_deg(settings, side)
    home = dict(zip(settings.joints, np.deg2rad(home_angles), strict=True))
    targets = []
    for joint in arm.get_active_joints():
        drive = settings
        if joint.name == settings.gripper_joint:
            drive = settings.get("gripper_drive", settings)
            lower, upper, reachable = jaw_range(settings, side, *joint.get_limits()[0])
            if calibration is not None:
                opening = np.clip(opening, *reachable)
            target = lower + (upper - lower) * opening / 100
        else:
            target = home[joint.name]
            if settings.get("domain", {}).get("profile") in ("sim2real", "stress", "mixed", "aggressive", "extreme"):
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
            device = os.getenv("SO101_RENDER_DEVICE")
            self.scene = (sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem(device)])
                          if device else sapien.Scene())
            configure_scene(self.scene, station.scene, domain)

        self.table = build_table(self.scene, station.layout, physics_only=physics_only, domain=domain)
        if not physics_only:
            self.tape = build_tape(self.scene, station.layout)
        self.right, self.left = build_followers(self.scene, station.layout, station.arm,
                                                physics_only=physics_only)
        if not physics_only:
            self.wrist_calibration = station.arm.get("ta")
            self.response = station.cameras.response or {}
            self.rgb_transform = {key: np.asarray(value["rgb"], np.float32)
                                  for key, value in self.response.items() if 'rgb' in value}
            wrists = self.wrist_calibration or {}
            self.left_wrist = add_wrist_camera(self.scene, self.left, station.cameras, wrists.get("left"))
            self.wrist = add_wrist_camera(self.scene, self.right, station.cameras, wrists.get("right"))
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
        grouped = os.getenv("SO101_GROUP_CAPTURE") == "1"
        if grouped:
            from .group_capture import CameraBatch

            if not hasattr(self, "_batch") or self._batch.cameras != tuple(cameras.values()):
                self._batch = CameraBatch(self.scene, cameras, getattr(self, "need_labels", False))
            colors, positions = self._batch.capture()
        else:
            for camera in cameras.values():
                camera.take_picture()
        result = {}
        for i, (role, camera) in enumerate(cameras.items()):
            rgba = colors[i] if grouped else camera.get_picture("Color")
            if rgba.dtype != np.uint8:
                np.clip(rgba, 0, 1, out=rgba)
                rgba *= 255
                rgba = rgba.astype(np.uint8)
            image = cv2.cvtColor(rgba, cv2.COLOR_RGBA2RGB)
            side = {"front": "front", "left_wrist": "left"}.get(role, "right")
            if side in self.rgb_transform:
                image = cv2.transform(image, self.rgb_transform[side])
            if role == "front":
                image = cv2.remap(image, self.front_map, None, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
            elif self.wrist_calibration is not None:
                sigma = self.wrist_calibration[side].near_sigma_px * image.shape[0] / 480
                position = positions[i] if grouped else camera.get_picture("Position")
                depth = -(position if position.ndim == 2 else position[:, :, 2])
                image = (focus_by_depth(image, depth, sigma, self.response[side])
                         if side in self.response else near_focus(image, depth, sigma))
            result[role] = image

        return result
