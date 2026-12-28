"""Track 1 camera approximations from Figure 1 and the supplied calibration."""

from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np
import sapien

from .camera_hardware import hinge, overhead_module, wire_arm, wrist_module
from .front import rebase_rays, source_pixels
from .wrist import OPTICAL, lens_from_mount, wrist_lens


def wrist_board_pose(wrist=None):
    """Center of the PCB on the reflected SO-101 carrier, in gripper coordinates."""
    if wrist is not None and "pcb_axes" in wrist:
        transform = np.eye(4)
        transform[:3, :3] = wrist["pcb_axes"]
        transform[:3, 3] = np.asarray(wrist["pcb_center_mm"]) / 1000
        return sapien.Pose(transform)
    angle = np.deg2rad(25)
    sine, cosine = np.sin(angle), np.cos(angle)
    # The rear mounting plane is 38.2 mm from the gripper origin.
    return sapien.Pose(np.array([
        [0, -1, 0, 0.0025],
        [-sine, 0, cosine, 0.07345],
        [-cosine, 0, -sine, 0.00894],
        [0, 0, 0, 1],
    ]))


def _wrist_board(scene, mount, board, rig, texture=None, length_mm=17.3, *, aligned=False):
    """Render the back of the 32 mm camera module visible from above."""
    # Lens looks along +X. Keep all visuals behind it, without a collision body.
    builder = scene.create_actor_builder()
    if aligned:
        from .camera_hardware import instrument_board

        mount.add_component(instrument_board(builder, board, length_mm))
        return
    builder.add_box_visual(board, rig.board_half_m, [0.009, 0.011, 0.012])
    if texture:
        wrist_module(builder, board, length_mm)
        root = Path(__file__).resolve().parents[3]
        material = sapien.render.RenderMaterial(roughness=0.45)
        material.base_color_texture = sapien.render.RenderTexture2D(str(root / texture))
        builder.add_visual_from_file(str(root / "assets/stations/wrist-board.obj"), board,
                                     material=material)
        mount.add_component(builder.build_render_component())
        return
    for z in (-0.013, 0.013):
        for y in np.linspace(-0.010, 0.010, 9):
            pad = board * sapien.Pose([-0.0012, y, z])
            builder.add_box_visual(pad, [0.0003, 0.00075, 0.001], [0.5, 0.45, 0.35])
    connector = board * sapien.Pose([-0.002, 0.009, 0])
    builder.add_box_visual(connector, [0.0015, 0.002, 0.005], [0.035] * 3)
    mount.add_component(builder.build_render_component())


def add_wrist_camera(scene, arm, calibration, wrist=None):
    """Mount the lens independently of the physical gripper and its collision meshes."""
    rig = calibration.rig
    mount = next(link.entity for link in arm.get_links() if link.name == rig.wrist_link)
    if wrist is not None and "wrist_focal_px" in wrist:
        # The fitted lens sits behind the old decorative board. Leave that
        # visual out so it cannot hide the workspace from the new camera.
        gripper = next(link.entity for link in arm.get_links() if link.name == "gripper_link")
        rotation = (gripper.pose.inv() * mount.pose).to_transformation_matrix()[:3, :3]
        pose = np.eye(4)
        pose[:3, 3], pose[:3, :3] = lens_from_mount(rotation, wrist)
        if calibration.show_wrist_board:
            if calibration.wrist_board_texture:
                carrier_board = wrist_board_pose(wrist)
                board = mount.pose.inv() * gripper.pose * carrier_board
                loop = None
                if calibration.visual_profile is not None:
                    # Different slack in the left and right camera leads.
                    if wrist["optical_side"] == "left":
                        loop = [(17, 52, 22), (33, 45, 23), (46, 28, 27), (49, 6, 36),
                                (40, -19, 35), (20, -23, 21), (4, -10, 10), (0, 0, 0)]
                    else:
                        loop = [(13, 52, 23), (23, 42, 28), (33, 26, 36), (35, 5, 39),
                                (30, -19, 43), (15, -25, 35), (3, -10, 14), (0, 0, 0)]
                wire_arm(scene, arm, carrier_board, detailed=calibration.high_fidelity,
                         wrist_loop=loop)
            else:
                board = sapien.Pose(pose) * sapien.Pose([-0.013, 0, 0])
            _wrist_board(scene, mount, board, rig, calibration.wrist_board_texture,
                         wrist.get("barrel_mm", 17.3), aligned=calibration.visual_profile is not None)
        if calibration.visual_profile is not None:
            from .aligned import lens_pose

            pose = lens_pose(pose, wrist)
        focal, _ = wrist_lens(calibration.width_px, calibration.height_px, wrist)
        fovy = 2 * np.arctan(calibration.height_px / (2 * focal))
        return scene.add_mounted_camera("Wrist", mount, sapien.Pose(pose),
                                        calibration.width_px, calibration.height_px,
                                        fovy, rig.near_m, rig.far_m)
    builder = scene.create_actor_builder()
    builder.add_box_visual(sapien.Pose([rig.bracket_x_m, 0, 0]), rig.bracket_half_m,
                           rig.bracket_rgb)
    builder.add_box_visual(sapien.Pose([rig.board_x_m, 0, 0]), rig.board_half_m,
                           rig.board_rgb)
    lens_pose = sapien.Pose([-rig.wrist_lens_half_length_m, 0, 0])
    builder.add_cylinder_visual(lens_pose, rig.wrist_lens_radius_m,
                                rig.wrist_lens_half_length_m, rig.wrist_lens_rgb)
    mount.add_component(builder.build_render_component())
    return scene.add_mounted_camera("Wrist", mount, sapien.Pose(), calibration.width_px, calibration.height_px,
                                    np.deg2rad(calibration.wrist_fovy_deg), rig.near_m, rig.far_m)


def add_front_camera(scene, station):
    """Housing and boom proportions are visual estimates. Lens height is measured."""
    c = station.cameras
    x, y, z = c.front_from_near_m, station.layout.working_width_m - c.front_from_left_m, c.front_height_m
    shift = c.front_viewpoint_delta_m
    if c.visual_profile is not None:
        from .aligned import viewpoint

        shift = viewpoint(shift)
    if shift is not None:
        if not c.high_fidelity:
            raise ValueError("The calibrated overhead view requires high_fidelity")
        x, y, z = np.array([x, y, z]) + shift
    rig = c.rig
    dark = rig.boom_rgb
    builder = scene.create_actor_builder()
    builder.add_box_visual(sapien.Pose([0, y, rig.foot_half_m[2]]), rig.foot_half_m, dark)
    tip_height = 0.063 if station.layout.table_asset else rig.tip_above_lens_m
    pivots = np.array([
        [0, y, 2 * rig.foot_half_m[2]],
        [rig.elbow_xz_m[0], y, rig.elbow_xz_m[1]],
        [x, y, z + tip_height],
    ])
    for start, end in pairwise(pivots):
        delta = end - start
        pitch = -np.arctan2(delta[2], delta[0])
        rotation = [np.cos(pitch/2), 0, np.sin(pitch/2), 0]
        for offset in (-rig.bar_offset_m, rig.bar_offset_m):
            pose = sapien.Pose((start + end)/2 + [0, offset, 0], rotation)
            builder.add_box_visual(pose, [np.linalg.norm(delta)/2, *rig.bar_half_yz_m], dark)
    if station.layout.table_asset:
        span = rig.bar_offset_m + rig.bar_half_yz_m[0]
        for pivot in pivots:
            hinge(builder, pivot, 1000 * span, dark)
        housing = overhead_module(builder, sapien.Pose([x, y, z]), pivots,
                                  compact_lead=c.visual_profile is not None)
    else:
        housing = None
        builder.add_box_visual(sapien.Pose([x, y, z + rig.housing_above_lens_m]), rig.housing_half_m, dark)
        builder.add_cylinder_visual(sapien.Pose([x, y, z + rig.front_lens_half_length_m], [2**-0.5, 0, 2**-0.5, 0]),
                                    rig.front_lens_radius_m, rig.front_lens_half_length_m, rig.front_lens_rgb)
    boom = builder.build_static(name="Front camera and articulated boom")
    if housing is not None:
        boom.add_component(housing)
    # Local +X looks down, local +Z points toward the follower bases.
    size = (c.width_px, c.height_px)
    k = np.array([[c.fx_px, 0, c.cx_px], [0, c.fy_px, c.cy_px], [0, 0, 1.]])
    distortion = np.asarray(c.distortion)
    projection, _ = cv2.getOptimalNewCameraMatrix(k, distortion, size, rig.projection_alpha, size)
    cx, cy = c.width_px / 2, c.height_px / 2
    projection[:2, 2] = [cx, cy]
    pixels = np.indices(size[::-1], dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    if c.high_fidelity:
        # Fill the intermediate film with useful rays. Keep the final sensor
        # grid identical, including the continuation at the corners.
        if c.visual_profile is not None:
            from .aligned import front_grid

            pixels = front_grid(pixels)
        rays = source_pixels(pixels, k, distortion, c.front_edge_radius_px)
        if shift is not None:
            axes = sapien.Pose(q=c.front_orientation_wxyz).to_transformation_matrix()[:3, :3] @ OPTICAL
            rays = rebase_rays(rays, axes, c.front_height_m, shift)
        size = (2 * c.width_px, 2 * c.height_px)
        cx, cy = np.array(size) / 2
        focal = (np.array([cx, cy]) - 5) / np.max(np.abs(rays), axis=(0, 1))
        projection = np.array([[focal[0], 0, cx], [0, focal[1], cy], [0, 0, 1.]])
    fovy = 2 * np.arctan(cy / projection[1, 1])
    camera = scene.add_camera("Front", *size, fovy, rig.near_m, rig.far_m)
    camera.entity.pose = sapien.Pose([x, y, z], c.front_orientation_wxyz)
    camera.set_perspective_parameters(rig.near_m, rig.far_m, projection[0, 0], projection[1, 1], cx, cy, 0)
    if shift is None:
        sampling_map = source_pixels(pixels, k, distortion, c.front_edge_radius_px, projection)
    else:
        sampling_map = (rays * focal + [cx, cy]).astype(np.float32)
    return camera, sampling_map


def look_at(eye, target):
    forward = np.subtract(target, eye)
    forward /= np.linalg.norm(forward)
    left = np.cross([0, 0, 1], forward)
    left /= np.linalg.norm(left)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((forward, left, np.cross(forward, left)))
    matrix[:3, 3] = eye
    return sapien.Pose(matrix)


class Orbit:
    def __init__(self, cfg):
        self.target = np.array(cfg.focus_m, dtype=float)
        self.distance = cfg.distance_m
        self.yaw, self.elevation = np.deg2rad([cfg.yaw_deg, cfg.elevation_deg])
        self.last = None
        self.changed = False

    def pose(self):
        radial = np.array([np.cos(self.yaw) * np.cos(self.elevation),
                           np.sin(self.yaw) * np.cos(self.elevation), np.sin(self.elevation)])
        return look_at(self.target + self.distance * radial, self.target)

    def zoom(self, factor):
        self.distance = float(np.clip(self.distance * factor, 0.045, 3))
        self.changed = True

    def mouse(self, event, x, y, flags, _):
        if event in (cv2.EVENT_LBUTTONDOWN, cv2.EVENT_RBUTTONDOWN):
            self.last = (x, y)
        elif event in (cv2.EVENT_LBUTTONUP, cv2.EVENT_RBUTTONUP):
            self.last = None
        elif event == cv2.EVENT_MOUSEMOVE and self.last is not None:
            dx, dy = x - self.last[0], y - self.last[1]
            self.last = (x, y)
            if flags & cv2.EVENT_FLAG_RBUTTON:
                axes = self.pose().to_transformation_matrix()
                self.target += (dx * axes[:3, 1] + dy * axes[:3, 2]) * self.distance * .002
            elif flags & cv2.EVENT_FLAG_LBUTTON:
                self.yaw -= dx * .008
                self.elevation = np.clip(self.elevation + dy * .008, -1.50, 1.50)
            self.changed = True
