"""Track 1 camera approximations from Figure 1 and the supplied calibration."""

from itertools import pairwise

import cv2
import numpy as np
import sapien

from .wrist import lens_from_mount


def _wrist_board(scene, mount, lens_pose, rig):
    """Render the back of the 32 mm camera module visible from above."""
    # Lens looks along +X. Keep all visuals behind it, without a collision body.
    builder = scene.create_actor_builder()
    board = lens_pose * sapien.Pose([-0.013, 0, 0])
    builder.add_box_visual(board, rig.board_half_m, [0.009, 0.011, 0.012])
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
            _wrist_board(scene, mount, sapien.Pose(pose), rig)
        focal = wrist["wrist_focal_px"] * calibration.height_px / 480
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
    rig = c.rig
    dark = rig.boom_rgb
    builder = scene.create_actor_builder()
    builder.add_box_visual(sapien.Pose([0, y, rig.foot_half_m[2]]), rig.foot_half_m, dark)
    pivots = np.array([
        [0, y, 2 * rig.foot_half_m[2]],
        [rig.elbow_xz_m[0], y, rig.elbow_xz_m[1]],
        [x, y, z + rig.tip_above_lens_m],
    ])
    for start, end in pairwise(pivots):
        delta = end - start
        pitch = -np.arctan2(delta[2], delta[0])
        rotation = [np.cos(pitch/2), 0, np.sin(pitch/2), 0]
        for offset in (-rig.bar_offset_m, rig.bar_offset_m):
            pose = sapien.Pose((start + end)/2 + [0, offset, 0], rotation)
            builder.add_box_visual(pose, [np.linalg.norm(delta)/2, *rig.bar_half_yz_m], dark)
    builder.add_box_visual(sapien.Pose([x, y, z + rig.housing_above_lens_m]), rig.housing_half_m, dark)
    builder.add_cylinder_visual(sapien.Pose([x, y, z + rig.front_lens_half_length_m], [2**-0.5, 0, 2**-0.5, 0]),
                                rig.front_lens_radius_m, rig.front_lens_half_length_m, rig.front_lens_rgb)
    builder.build_static(name="Front camera and articulated boom")
    # Local +X looks down, local +Z points toward the follower bases.
    size = (c.width_px, c.height_px)
    k = np.array([[c.fx_px, 0, c.cx_px], [0, c.fy_px, c.cy_px], [0, 0, 1.]])
    distortion = np.asarray(c.distortion)
    projection, _ = cv2.getOptimalNewCameraMatrix(k, distortion, size, rig.projection_alpha, size)
    cx, cy = c.width_px / 2, c.height_px / 2
    projection[:2, 2] = [cx, cy]
    fovy = 2 * np.arctan(cy / projection[1, 1])
    camera = scene.add_camera("Front", *size, fovy, rig.near_m, rig.far_m)
    camera.entity.pose = sapien.Pose([x, y, z], c.front_orientation_wxyz)
    camera.set_perspective_parameters(rig.near_m, rig.far_m, projection[0, 0], projection[1, 1], cx, cy, 0)
    pixels = np.indices(size[::-1], dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    sampling_map = cv2.undistortPoints(pixels.reshape(-1, 1, 2), k, distortion,
                                      P=projection).reshape(pixels.shape)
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
