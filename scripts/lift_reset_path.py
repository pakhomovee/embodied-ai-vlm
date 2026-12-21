"""Kinematic Lift reset rehearsal using the two jaw meshes. No device I/O."""

import itertools
import xml.etree.ElementTree as ET
from functools import cache

import cv2 as cv
import numpy as np

from console.mt06_b.arm_limits import LIMITS
from scripts.verify_follower_pose import URDF, gripper, transform


def _origin(node):
    xyz = np.fromstring(node.get("xyz"), sep=" ")
    rpy = np.fromstring(node.get("rpy"), sep=" ")
    rotation = np.eye(3)
    for rv in np.diag(rpy)[::-1]:
        rotation = rotation @ cv.Rodrigues(rv)[0]
    return transform(rotation, xyz * 1000)


def _mesh(link, filename):
    collision = next(
        c for c in link.findall("collision") if c.find("geometry/mesh").get("filename").endswith(filename)
    )
    mesh = collision.find("geometry/mesh")
    file = URDF.parent / mesh.get("filename")
    # The supplied fixed finger is ASCII STL in mm. The moving jaw is binary STL in m.
    with file.open("rb") as stream:
        if stream.read(5) == b"solid":
            vertices = np.array([s.split()[1:] for s in stream if b"vertex" in s], float)
        else:
            stream.seek(80)
            count = int.from_bytes(stream.read(4), "little")
            triangle = np.dtype([("normal", "<3f4"), ("points", "<f4", (3, 3)), ("flags", "<u2")])
            if file.stat().st_size != 84 + 50 * count:
                raise ValueError(f"Bad triangle count in {file}")
            vertices = np.fromfile(stream, triangle, count)["points"].reshape(-1, 3)
    scale = np.fromstring(mesh.get("scale", "1 1 1"), sep=" ") * 1000
    points = np.unique(vertices, axis=0) * scale
    pose = _origin(collision.find("origin"))
    return np.einsum("ij,kj->ik", points, pose[:3, :3]) + pose[:3, 3]


@cache
def jaws():
    robot = ET.parse(URDF)
    fixed = _mesh(robot.find("link[@name='gripper_link']"), "Wrist_Cam_Mount_32x32_UVC_Module_SO101.stl")
    moving = _mesh(robot.find("link[@name='moving_jaw_so101_v1_link']"), "moving_jaw_so101_v1.stl")
    joint = robot.find("joint[@name='gripper']")
    axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
    limits = [float(joint.find("limit").get(k)) for k in ("lower", "upper")]
    return fixed, moving, _origin(joint.find("origin")), axis, limits


def heights(q):
    """Signed minimum height of each jaw relative to the modeled table, in mm."""
    fixed, moving, pivot, axis, limits = jaws()
    angle = np.interp(q[5], [0, 100], limits)
    t = gripper(q)
    u = t @ pivot @ transform(cv.Rodrigues(axis * angle)[0], [0, 0, 0])
    return [
        np.einsum("ij,j->i", mesh, pose[2, :3]).min() + pose[2, 3]
        for mesh, pose in ((fixed, t), (moving, u))
    ]


def clearance(states, bias):
    """Sample both angle conventions, including intermediate points between commands."""
    states = np.asarray(states, dtype=float)
    if states.ndim != 2 or states.shape[1] != 6 or not len(states) or not np.isfinite(states).all():
        raise ValueError("Invalid joint path")
    samples = [states[0]]
    for a, b in itertools.pairwise(states):
        steps = max(1, int(np.ceil(np.max(abs(b - a)) / LIMITS.workspace.sample_deg)))
        samples.extend(np.linspace(a, b, steps + 1)[1:])
    report = {}
    for name, shift in (("console", np.zeros(6)), ("fitted", bias)):
        z = np.array([heights(q + shift) for q in samples])
        if not np.isfinite(z).all():
            raise ValueError("Invalid jaw heights")
        report[name] = {"min_mm": round(float(z.min()), 2), "end_mm": round(float(z[-1].min()), 2)}
    return report


def staged(start, target, step):
    """Return a virtual path. First raise clearance, then coordinate the remaining travel."""
    if start[1] - target[1] < 10:
        raise ValueError("Shoulder approach is specific to the saved start")
    waypoint = start.copy()
    waypoint[1] -= 10
    path = [start]
    for end in (waypoint, target):
        count = int(np.ceil(np.max(abs(end - path[-1]) / step)))
        path.extend(np.linspace(path[-1], end, count + 1)[1:])
    return np.array(path)
