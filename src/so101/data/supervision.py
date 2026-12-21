"""Training-only geometric labels aligned to the observation BEFORE each command."""
import gzip
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

from so101.actuator.ta import joint_offsets_deg, root_offset_m
from so101.simulator.front import rebase_rays, sensor_pixel
from so101.simulator.wrist import OPTICAL, ta_camera_pose


def diagnostics(demo):
    if not demo.diagnostics:
        raise ValueError(f"{demo.directory} has no step diagnostics")
    with gzip.open(demo.diagnostics, "rt") as f:
        for t in range(len(demo.actions)):
            row = json.loads(next(f))
            if row["frame"] != t or row["step"] != t + 1:
                raise ValueError("Misaligned simulator diagnostics")
            yield row


def rotation(q):
    w, x, y, z = np.asarray(q) / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def center(pose, height_m=.03):
    # The SO-101 block URDF origin is at one face, including when that face is vertical.
    return np.array(pose[:3]) + height_m / 2 * rotation(pose[3:])[:, 2]


def aligned_geometry(demo):
    spawn = demo.metadata["reset"]["spawn"]
    centers = {role: center(item["settled_pose"], item.get("size_mm", [30]*3)[2] / 1000)
               for role, item in spawn.get("objects", {"red": spawn}).items()}
    grasp = False
    for row in diagnostics(demo):
        yield centers, grasp
        centers = ({role: np.array(x) for role, x in row["object_centers_m"].items()}
                   if "object_centers_m" in row else {"red": center(row["cube_pose"])})
        grasp = row["grasped"]


def wrist_chain(arm, *, camera=True, side="right"):
    path = Path(__file__).resolve().parents[3] / arm["urdf"]
    robot = ET.parse(path)
    chain = []
    names = list(arm["joints"])
    if camera:
        names.append("gripper_camera_joint")
    offsets = np.deg2rad(joint_offsets_deg(arm, side))
    for i, name in enumerate(names):
        joint = robot.find(f"./joint[@name='{name}']")
        origin = joint.find("origin")
        xyz = np.fromstring(origin.get("xyz"), sep=" ")
        rpy = np.fromstring(origin.get("rpy"), sep=" ")
        matrix = np.eye(3)
        for axis, angle in zip(np.eye(3), rpy, strict=True):
            matrix = cv2.Rodrigues(axis * angle)[0] @ matrix
        if name == "gripper_camera_joint" and "ta" in arm:
            xyz, matrix = ta_camera_pose(xyz, matrix, arm["ta"][side])
        tag = joint.find("axis")
        axis = np.fromstring(tag.get("xyz"), sep=" ") if tag is not None else np.zeros(3)
        # Bake the static calibration into the chain. Callers still pass the
        # same follower angles that JointDrive.read exposes to the policy.
        if i == 0:
            xyz += root_offset_m(arm, side)
        if i < len(offsets) and offsets[i]:
            matrix = matrix @ cv2.Rodrigues(axis * offsets[i])[0]
        chain.append((xyz, matrix, axis))
    return chain


def wrist_pose(layout, chain, state, *, side="right"):
    p = np.array([layout["root_forward_m"], layout["mount_edge_margin_m"] + layout["mount_width_m"] / 2,
                  layout["root_height_m"]])
    if side == "left":
        p[1] = layout["working_width_m"] - p[1]
    elif side != "right":
        raise ValueError(f"Unknown follower {side}")
    r = np.eye(3)
    angles = list(np.deg2rad(state[:5]))
    if len(chain) == 6:
        angles.append(0.)  # fixed camera joint
    for (offset, basis, axis), angle in zip(chain, angles, strict=True):
        p += r @ offset
        r = r @ basis @ cv2.Rodrigues(axis * angle)[0]
    return p, r


def project(point, pose, intrinsics, distortion, size, edge_radius_px=None, shift=None):
    p, r = pose
    eye = p if shift is None else p + np.asarray(shift)
    forward, left, up = r.T @ (point - eye)
    if forward <= .01:
        return [-1., -1.]
    if edge_radius_px is not None:
        ray = np.array([-left, -up]) / forward
        if shift is not None:
            ray = rebase_rays(ray, r @ OPTICAL, eye[2], -np.asarray(shift))
        return sensor_pixel(ray, intrinsics, distortion, edge_radius_px) / size
    pixel = cv2.projectPoints(np.array([-left, -up, forward]), np.zeros(3), np.zeros(3),
                              intrinsics, distortion)[0].reshape(2)
    return pixel / size


def supervision(demo):
    setup = demo.metadata["config"]["setup"]
    c, layout = setup["cameras"], setup["layout"]
    size = np.array([c["width_px"], c["height_px"]])
    front = (np.array([c["front_from_near_m"], layout["working_width_m"] - c["front_from_left_m"],
                       c["front_height_m"]]), rotation(c["front_orientation_wxyz"]))
    k = np.array([[c["fx_px"], 0, c["cx_px"]], [0, c["fy_px"], c["cy_px"]], [0, 0, 1.]])
    f = size[1] / (2 * np.tan(np.deg2rad(c["wrist_fovy_deg"]) / 2))
    wrist_cal = setup["arm"].get("ta", {}).get("right", {})
    if "wrist_focal_px" in wrist_cal:
        f = wrist_cal["wrist_focal_px"] * size[1] / 480
    wk = np.array([[f, 0., size[0] / 2], [0., f, size[1] / 2], [0, 0, 1]])
    wk[:2, 2] += np.asarray(wrist_cal.get("wrist_center_shift_px", [0, 0])) * size[1] / 480
    wd = np.array([wrist_cal.get("wrist_k1", 0.), 0., 0., 0.])
    chain = wrist_chain(setup["arm"])
    result = []
    for (centers, grasp), state in zip(aligned_geometry(demo), demo.states, strict=True):
        xy = [project(centers[color], front, k, np.array(c["distortion"]), size,
                      c.get("front_edge_radius_px"), c.get("front_viewpoint_delta_m"))
              for color in ("red", "green") if color in centers]
        wrist = wrist_pose(layout, chain, state)
        xy.append(project(centers["red"], wrist, wk, wd, size))
        row = {"xy": np.asarray(xy, np.float32), "grasp": np.float32(grasp)}
        if "green" in centers:
            row["alignment"] = ((centers["red"] - centers["green"])[:2] / .166).astype(np.float32)
        result.append(row)
    return result


def visible_labels(row, rgb):
    """Mask offscreen projections and occluded patches using unaugmented RGB color evidence."""
    h, w = rgb.shape[-2:]
    valid = []
    for i, (x, y) in enumerate(row["xy"]):
        wrist = i == len(row["xy"]) - 1
        if not (0 <= x < 1 and 0 <= y < 1):
            valid.append(False)
            continue
        cx, cy = int(w * x), int(h * y)
        radius = max(2, round(w * (.08 if wrist else .04)))
        patch = rgb[int(wrist), :, max(0, cy-radius):cy+radius+1, max(0, cx-radius):cx+radius+1]
        r, g, b = patch.astype(np.int16)
        main, other = (r, g) if wrist or i == 0 else (g, r)
        valid.append(np.count_nonzero(main - np.maximum(other, b) > 25) >= 3)
    return {**row, "visible": np.array(valid)}
