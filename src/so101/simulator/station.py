"""Geometry shared by the task scene and the asset gallery."""

from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import sapien

from so101.actuator.ta import jaw_range, joint_offsets_deg, root_offset_m

from . import aligned, fingers, follower_hardware
from .cameras import add_front_camera, add_wrist_camera
from .objects import build_tape
from .sensor import top_response, wrist_response
from .setup import default_station
from .wrist import focus_by_depth, near_focus, ta_mount_pose, wrist_lens

_SCENE_CONFIG = Lock()


def _make_scene(settings):
    """Set an optional impact threshold only while this CPU system is created.

    SAPIEN 3 reads the process default when constructing a PhysX system. Never
    change an existing scene or leave the calibration active for other tasks.
    """
    threshold = settings.get("bounce_threshold_m_s")
    with _SCENE_CONFIG:
        if threshold is None:
            system = sapien.physx.PhysxCpuSystem()
        else:
            if not np.isfinite(threshold) or threshold < 0:
                raise ValueError("Invalid contact bounce threshold")
            before = sapien.physx.get_scene_config()
            local = sapien.physx.get_scene_config()
            local.bounce_threshold = threshold
            try:
                sapien.physx.set_scene_config(local)
                system = sapien.physx.PhysxCpuSystem()
            finally:
                sapien.physx.set_scene_config(before)
    return sapien.Scene([system, sapien.render.RenderSystem()])


def configure_scene(scene, settings, *, diffuse=False):
    scene.set_timestep(1 / settings.physics_hz)
    if diffuse:
        # One shadow-casting key plus broad room fill soften boom shadows.
        scene.set_ambient_light([0.55, 0.54, 0.53])
        for direction, power, shadow in [([-0.13, 0.035, -1], 0.74, True), ([0.21, -0.16, -1], 0.24, False)]:
            scene.add_directional_light(direction, [power]*3, shadow=settings.shadows and shadow,
                                        shadow_scale=1.35, shadow_near=-1.2, shadow_far=1.2)
        scene.add_directional_light([-0.6, 0.4, -1], [0.35]*3, shadow=False)
        return
    scene.set_ambient_light(settings.ambient_rgb)
    if "fill_rgb" in settings:
        scene.add_directional_light([0.6, -0.8, -0.3], settings.fill_rgb, shadow=False)
    shadow_extent = settings.get("shadow_extent_m", 10.0)
    scene.add_directional_light(
        settings.light_direction, settings.light_rgb, shadow=settings.shadows,
        shadow_scale=settings.get("shadow_scale", 10.0),
        shadow_near=-shadow_extent, shadow_far=shadow_extent,
    )


def _attach_sections(entity, link, record, axis, cuts, *, clip=False, tip_patch=False,
                     split_housing=False, pad_patch_mm=None):
    """Approximate a stepped finger with local convex hulls in the link frame."""
    component = entity.find_component_by_type(sapien.physx.PhysxArticulationLinkComponent)
    visual = entity.find_component_by_type(sapien.render.RenderBodyComponent)
    mesh, = [s for s in visual.render_shapes if Path(s.filename).name == Path(record.filename).name]
    # Mirroring the fixed jaw reverses triangle winding, including its camera bracket.
    if np.prod(mesh.scale) < 0 and mesh.front_face != "clockwise":
        # SAPIEN locks winding on attachment. Reattach clones before scene insertion.
        corrected = sapien.render.RenderBodyComponent()
        for shape in visual.render_shapes:
            copy = shape.clone()
            if shape == mesh:
                copy.front_face = "clockwise"
            corrected.attach(copy)
        entity.remove_component(visual)
        entity.add_component(corrected)
    transform = mesh.local_pose.to_transformation_matrix()
    vertices = np.vstack([part.vertices for part in mesh.parts]) * mesh.scale
    points = np.einsum("ij,kj->ik", vertices, transform[:3, :3]) + transform[:3, 3]
    if not np.isfinite(points).all():
        raise ValueError("Non-finite jaw geometry")
    sections = np.digitize(points[:, axis], cuts)
    pieces = (points[sections == i] for i in range(len(cuts) + 1))
    if clip or split_housing:
        triangles = []
        offset = 0
        for part in mesh.parts:
            triangles.append(part.triangles.reshape(-1, 3) + offset)
            offset += len(part.vertices)
        triangles = np.vstack(triangles)
        if clip:
            pieces = fingers.clipped_sections(points, triangles, axis, cuts)
        if split_housing:
            # The single upper hull can span air between the camera bracket
            # and the motor housing. Keep the existing distal finger hull.
            # Split only the upper housing at its outer edge in local X.
            region = points[:, 2] >= cuts[-1]
            upper = triangles[region[triangles].all(axis=1)]
            local = np.searchsorted(np.flatnonzero(region), upper)
            bracket = fingers.clipped_sections(points[region], local, 0, [-.017])
            pieces = [*list(pieces)[:-1], *bracket]
    for index, subset in enumerate(pieces):
        shape = sapien.physx.PhysxCollisionShapeConvexMesh(subset * 1000, [.001] * 3, record.material)
        if pad_patch_mm is not None and index < 2:
            # Both gripping faces on each clipped finger have a finite
            # torsional contact patch. Leave all proximal hulls unchanged.
            radius, minimum = pad_patch_mm
            shape.patch_radius = radius * .001
            shape.min_patch_radius = minimum * .001
        elif tip_patch and index == 0:
            # Distal fixed finger only. The mount and the moving jaw retain
            # their original contact mechanics and all clearances stay fixed.
            shape.patch_radius = .003
            shape.min_patch_radius = .001
        shape.set_collision_groups(link.collision_groups)
        component.attach(shape)
    return component


def _split_jaw_arm(loader, urdf, scene, calibration=None, *, side="right", detailed=False):
    """Keep the bundled fixed finger separate from the bulky camera mount above it."""
    builder = loader.load_file_as_articulation_builder(urdf)
    if detailed:
        follower_hardware.finish_follower(builder)
    jaw = next(link for link in builder.link_builders if link.name == "gripper_link")
    filename = "Wrist_Cam_Mount_32x32_UVC_Module_SO101.stl"
    if calibration is not None:
        joint = next(b for b in builder.link_builders if b.name == "camera_link").joint_record
        pose = (joint.pose_in_parent * joint.pose_in_child.inv()).to_transformation_matrix()
        pose[:3, 3], pose[:3, :3] = ta_mount_pose(pose[:3, 3], pose[:3, :3], calibration)
        joint.pose_in_parent = sapien.Pose(pose) * joint.pose_in_child
        # The mount and fixed finger share a mesh. Reflect across the gripper's
        # XZ plane, keeping the fixed finger opposite the moving jaw. The split
        # collision hulls below are built from the same reflected vertices.
        carrier, = [v for v in jaw.visual_records if Path(v.filename).name == filename]
        carrier.scale = np.asarray(carrier.scale) * [1, -1, 1]
        carrier.pose = sapien.Pose(carrier.pose.p * [1, -1, 1], carrier.pose.q)
        # The servo casing shares planes with the printed carrier at x=-15
        # and z=-11 mm. Inset its visual by about 0.1 mm to avoid depth ties.
        servo, = [v for v in jaw.visual_records if Path(v.filename).name == "sts3215_03a_v1.stl"]
        servo.scale = np.asarray(servo.scale) * 0.993
        moving = next(b for b in builder.link_builders if b.name == "moving_jaw_so101_v1_link")
        moving_collision, = moving.collision_records
        moving.collision_records.remove(moving_collision)
    original, = [r for r in jaw.collision_records if Path(r.filename).name == filename]
    jaw.collision_records.remove(original)
    clip = calibration is not None and calibration.get("clip_fingers", False)
    if calibration is not None and calibration.get("flex_stiffness", 0):
        moving = fingers.add_flex_link(builder, moving)
        if "pad_limits_m" in calibration:
            moving.set_joint_properties("prismatic", [list(calibration.pad_limits_m)],
                                        sapien.Pose(), sapien.Pose())
    entities = builder.build_entities()
    # Below -39 mm in the URDF gripper frame only the finger remains. A single
    # convex hull bridges the empty space from the camera bracket to the tip.
    stepped = calibration is not None and calibration.get("stepped_pads", False)
    fixed_cuts = [-.090, -.080, -.060, -.039] if stepped else [-.039]
    if clip:
        fixed_cuts = fingers.FIXED_CUTS
    patch = calibration.get("pad_patch_mm") if clip else None
    tip_patch = calibration is not None and calibration.get("fixed_tip_patch", False)
    split = calibration is not None and calibration.get("split_housing", False)
    component = _attach_sections(entities[jaw.index], jaw, original, 2, fixed_cuts,
                                 clip=clip, tip_patch=tip_patch, split_housing=split,
                                 pad_patch_mm=patch)
    if calibration is not None:
        # Local -Y runs from the moving pivot to the tip. Split at the pad
        # and pivot shoulders to keep the recessed gripping surface clear.
        moving_cuts = [-.069, -.059, -.027] if stepped else [-.069, -.027]
        if clip:
            moving_cuts = fingers.MOVING_CUTS
        _attach_sections(entities[moving.index], moving, moving_collision, 1, moving_cuts,
                         clip=clip, pad_patch_mm=patch)
    if calibration is not None and calibration.get("flex_stiffness", 0):
        # The extra joint makes the originally adjacent fixed/moving pair
        # non-adjacent. Preserve the URDF parent-child collision exclusion.
        for link in (jaw, moving):
            body = entities[link.index].find_component_by_type(sapien.physx.PhysxArticulationLinkComponent)
            for shape in body.get_collision_shapes():
                groups = list(shape.get_collision_groups())
                groups[2] |= 1 << 14
                groups[3] = 1 if side == "right" else 2
                shape.set_collision_groups(groups)
    for entity in entities:
        scene.add_entity(entity)
    return component.articulation


def _add_follower(scene, layout, lateral_center, angles, opening, settings, *, split_fixed_jaw=False, side="right", detailed=False):
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    urdf = str(Path(__file__).resolve().parents[3] / settings.urdf)
    calibration = settings.get("ta", {}).get(side)
    if split_fixed_jaw or calibration is not None:
        arm = _split_jaw_arm(loader, urdf, scene, calibration, side=side, detailed=detailed)
    else:
        arm = loader.load(urdf)
    # Bounds of base_so101_v2.stl after its base_link collision origin transform.
    # Align the shell's rear face with x=0 and its underside with z=0.
    origin = np.array([layout.root_forward_m, lateral_center, layout.root_height_m])
    arm.set_root_pose(sapien.Pose(origin + root_offset_m(settings, side)))
    home_angles = np.asarray(angles) + joint_offsets_deg(settings, side)
    home = dict(zip(settings.joints, np.deg2rad(home_angles), strict=True))
    targets = []
    for joint in arm.get_active_joints():
        if joint.name == fingers.FLEX_JOINT:
            stiffness = float(calibration.flex_stiffness)
            joint.set_drive_properties(stiffness, 2 * np.sqrt(stiffness * .0108))
            joint.set_drive_target(0.)
            targets.append(0.)
            continue
        extension = settings.get("simulation_travel_deg", {}).get(joint.name)
        if extension is not None:
            extra = np.asarray(extension, dtype=float)
            if (joint.name not in settings.joints or extra.shape != (2,)
                    or not np.isfinite(extra).all() or np.any((extra < 0) | (extra > 10))):
                raise ValueError(f"Invalid simulator travel for {joint.name}")
            joint.set_limits(joint.get_limits() + np.deg2rad(extra * [-1, 1]))
        drive = settings
        if joint.name == settings.gripper_joint:
            drive = settings.get("gripper_drive", settings)
            lower, upper, reachable = jaw_range(settings, side, *joint.get_limits()[0])
            if calibration is not None:
                opening = np.clip(opening, *reachable)
            target = lower + (upper - lower) * opening / 100
        else:
            target = home[joint.name]
        targets.append(target)
        damping = drive.damping
        if joint.name == settings.gripper_joint and calibration is not None:
            damping = calibration.get("jaw_damping", damping)
        joint.set_drive_properties(drive.stiffness, damping, force_limit=drive.force_limit)
        joint.set_drive_target(target)
    if "jaw_material" in settings:
        material = scene.create_physical_material(**settings.jaw_material)
        for link in arm.links:
            if link.name in ("gripper_link", "moving_jaw_so101_v1_link"):
                for shape in link.get_collision_shapes():
                    shape.physical_material = material
    if detailed:
        follower_hardware.add_fittings(scene, arm, layout.table_thickness_m)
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


def build_followers(scene, layout, settings=None, *, split_fixed_jaw=False, detailed=False):
    if settings is None:
        settings = default_station().arm
    center = layout.mount_edge_margin_m + layout.mount_width_m / 2
    right = _add_follower(scene, layout, center, settings.right_home_deg, settings.right_open_pct, settings,
                          split_fixed_jaw=split_fixed_jaw, detailed=detailed)
    left = _add_follower(scene, layout, layout.working_width_m - center,
                         settings.left_home_deg, settings.left_open_pct, settings, side="left", detailed=detailed)
    return right, left


class TabletopScene:
    """Mounted followers and synchronized RGB cameras on the course tabletop."""

    def __init__(self, station, arm_settle_steps, *, split_fixed_jaw=False):
        self.aligned = station.cameras.visual_profile is not None
        if self.aligned:
            aligned.validate(station)
        self.scene = _make_scene(station.scene)
        self.high_fidelity = station.cameras.high_fidelity
        if self.aligned:
            aligned.lighting(self.scene, station.scene)
        else:
            configure_scene(self.scene, station.scene, diffuse=self.high_fidelity and "fill_rgb" not in station.scene)

        self.table = build_table(self.scene, station.layout)
        self.tape = build_tape(self.scene, station.layout, measured=self.high_fidelity)
        self.right, self.left = build_followers(self.scene, station.layout, station.arm, split_fixed_jaw=split_fixed_jaw, detailed=self.high_fidelity)
        self.wrist_calibration = station.arm.get("ta")
        self.response = station.cameras.response or {}
        self.rgb_transform = {
            stream: np.asarray(settings["rgb"], dtype=np.float32)
            for stream, settings in self.response.items()
            if "rgb" in settings
        }
        wrists = self.wrist_calibration or {}
        if self.aligned:
            wrists = {side: aligned.wrist_optics(cfg, side) for side, cfg in wrists.items()}
        self.wrist_maps = {
            side: wrist_lens(station.cameras.width_px, station.cameras.height_px, cal)[1]
            for side, cal in wrists.items() if cal.get("wrist_k1") or cal.get("wrist_center_shift_px")
        }
        self.left_wrist = add_wrist_camera(self.scene, self.left, station.cameras, wrists.get("left"))
        self.wrist = add_wrist_camera(self.scene, self.right, station.cameras, wrists.get("right"))
        self.front, self.front_map = add_front_camera(self.scene, station)

        # Let both mounted arms settle into their drive targets before spawning the cube.
        for _ in range(arm_settle_steps):
            self.scene.step()

    def images(self, dual_arm=False, *, views=None):
        """Capture every requested RGB image at the same physics state."""
        self.scene.update_render()
        result = {}
        cameras = {"front": ("front", self.front)}
        if dual_arm:
            cameras.update(left_wrist=("left", self.left_wrist), right_wrist=("right", self.wrist))
        else:
            cameras["wrist"] = ("right", self.wrist)
        if views is not None:
            cameras = {role: cameras[role] for role in views}
        for role, (stream, camera) in cameras.items():
            camera.take_picture()
            color = camera.get_picture("Color")[:, :, :3]
            image = (color.clip(0, 1) * 255).astype(np.uint8)
            if self.aligned:
                warp = self.front_map if role == "front" else self.wrist_maps.get(stream)
                result[role] = aligned.capture(image, camera, warp, stream)
                continue
            if stream in self.rgb_transform:
                image = cv2.transform(image, self.rgb_transform[stream])
            if role == "front":
                if self.high_fidelity:
                    image = cv2.GaussianBlur(image, (7, 7), 1.03)
                image = cv2.remap(image, self.front_map, None, cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_REPLICATE)
                if self.high_fidelity:
                    depth = cv2.remap(-camera.get_picture("Position")[:, :, 2], self.front_map,
                                      None, cv2.INTER_NEAREST)
                    image = top_response(image, depth, uncorrected=stream not in self.rgb_transform)
            elif self.wrist_calibration is not None:
                sigma = self.wrist_calibration[stream].near_sigma_px * image.shape[0] / 480
                depth = -camera.get_picture("Position")[:, :, 2]
                if stream in self.wrist_maps:
                    warp = self.wrist_maps[stream]
                    image = cv2.remap(image, warp, None, cv2.INTER_LINEAR)
                    depth = cv2.remap(depth, warp, None, cv2.INTER_NEAREST)
                if self.high_fidelity:
                    image = wrist_response(image, depth, left=stream == "left",
                                           uncorrected=stream not in self.rgb_transform)
                if stream in self.response:
                    image = focus_by_depth(image, depth, sigma, self.response[stream])
                else:
                    image = near_focus(image, depth, sigma)
            result[role] = image
        return result
