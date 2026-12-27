"""Top-down grasp kinematics for the SO-101 follower, built on SAPIEN's Pinocchio model.

Frames are world frames unless named otherwise. The tool frame is the URDF
``gripper_frame_link``. In the verified Lift reference grasp (seed 887) its z axis
points straight down, its x and y axes are aligned with the cube faces, and the cube
centre sits at a fixed offset in tool coordinates. ``GRASP_OFFSET`` stores that offset,
so ``grasp_frame(center, yaw)`` gives the tool pose that places the jaws around a cube
centred at ``center``.
"""
from functools import lru_cache
from math import atan2, pi
import xml.etree.ElementTree as ET

import numpy as np
import sapien
from transforms3d.quaternions import mat2quat

TOOL_LINK = "gripper_frame_link"
# Tool-frame position of the grasp centre relative to the tool origin, from the
# seed-887 reference grasp (cube centre seen from gripper_frame_link).
GRASP_OFFSET = np.array([-0.0259, 0.0, -0.004])
ROLL = 4  # index of wrist_roll in console order
ROTATION_WEIGHT_M = 0.1  # IK: metres of position error that weigh as much as one radian


def down_rotation(yaw, tilt=0.0):
    """Tool rotation with x (the jaw axis) at ``yaw`` and z pointing down, then tilted by
    ``tilt`` radians about the jaw axis. The jaws stay horizontal, so a tilted grasp still
    squeezes two vertical faces. With five joints, a tilted tool is reachable only when
    the jaw axis is perpendicular to the arm's pan plane."""
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, s, 0.0], [s, -c, 0.0], [0.0, 0.0, -1.0]])
    ct, st = np.cos(tilt), np.sin(tilt)
    return rotation @ np.array([[1.0, 0.0, 0.0], [0.0, ct, -st], [0.0, st, ct]])


def grasp_frame(center, yaw, tilt=0.0):
    """Tool pose whose grasp centre is at ``center`` (world) with face yaw ``yaw``."""
    rotation = down_rotation(yaw, tilt)
    position = np.asarray(center, dtype=float) - rotation @ GRASP_OFFSET
    return sapien.Pose(position, mat2quat(rotation))


def face_yaws(pose):
    """The four yaws (radians) that align the jaws with the vertical faces of a cube pose."""
    matrix = pose.to_transformation_matrix()[:3, :3]
    vertical = int(np.argmax(abs(matrix[2])))
    axis = matrix[:, (vertical + 1) % 3]
    base = atan2(axis[1], axis[0])
    return [wrap(base + k * pi / 2) for k in range(4)]


def wrap(angle):
    return (angle + pi) % (2 * pi) - pi


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(axis, angle):
    x, y, z = axis
    c, s, t = np.cos(angle), np.sin(angle), 1 - np.cos(angle)
    return np.array([[t * x * x + c, t * x * y - s * z, t * x * z + s * y],
                     [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
                     [t * x * z - s * y, t * y * z + s * x, t * z * z + c]])


@lru_cache(maxsize=None)
def urdf_chain(path, tip=TOOL_LINK):
    """Joints from the root link to ``tip``: (name, type, origin 4x4, axis)."""
    root = ET.parse(path).getroot()
    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain, link = [], tip
    while link in by_child:
        joint = by_child[link]
        origin = joint.find("origin")
        xyz = [float(v) for v in (origin.get("xyz", "0 0 0") if origin is not None else "0 0 0").split()]
        rpy = [float(v) for v in (origin.get("rpy", "0 0 0") if origin is not None else "0 0 0").split()]
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = _rpy(*rpy), xyz
        axis = joint.find("axis")
        axis = np.array([float(v) for v in axis.get("xyz").split()]) if axis is not None else np.zeros(3)
        chain.append((joint.get("name"), joint.get("type"), transform, axis))
        link = joint.find("parent").get("link")
    return tuple(reversed(chain))


def default_urdf():
    from omegaconf import OmegaConf
    from so101.config import CONFIGS
    return str(CONFIGS.parent / OmegaConf.load(CONFIGS / "actuation" / "follower.yaml").urdf)


class ArmKinematics:
    """Forward and inverse kinematics in console units for one follower.

    Pure NumPy on the URDF chain the simulator loads, so it does not need SAPIEN's
    optional Pinocchio model (absent from the macOS wheel). IK is damped least squares
    on position and orientation over the five arm joints.
    """

    def __init__(self, root_pose, limits_deg, names, urdf=None, offset_deg=None):
        """``root_pose``: the follower base pose (sapien.Pose). ``limits_deg``: 5 x 2 joint limits
        in follower degrees. ``offset_deg``: follower angle plus this gives the URDF angle
        (zero on the nominal station, fitted per joint by ``setup=ta_fixed``)."""
        self.root_pose = root_pose
        self.offset_deg = np.zeros(5) if offset_deg is None else np.asarray(offset_deg, dtype=float)[:5]
        self.chain = urdf_chain(urdf or default_urdf())
        chain_names = [name for name, kind, _, _ in self.chain if kind != "fixed"]
        if chain_names != list(names[:5]):
            raise ValueError(f"URDF chain {chain_names} does not match the drive joints {list(names[:5])}")
        self.root = root_pose.to_transformation_matrix()
        # The point the arm turns about, about 4 cm in front of the base origin.
        self.pan_xy = self._frames(np.zeros(5))[2][0][:2]
        # Keep IK targets a little inside the limits so the clipped target is the solved one.
        self.limits = np.asarray(limits_deg, dtype=float)[:5] + np.array([1.0, -1.0])

    @classmethod
    def for_follower(cls, arm, drive, urdf=None):
        """Kinematics of a simulated follower (its articulation and joint drive)."""
        return cls(arm.root_pose, drive.limits[:5], drive.names, urdf,
                   getattr(drive, "offset_deg", None))

    def _frames(self, joints_deg):
        """Tool transform plus each arm joint's world axis and origin."""
        transform = self.root.copy()
        angles = iter(np.deg2rad(np.asarray(joints_deg[:5], dtype=float) + self.offset_deg))
        axes, origins = [], []
        for _, kind, origin, axis in self.chain:
            transform = transform @ origin
            if kind != "fixed":
                axes.append(transform[:3, :3] @ axis)
                origins.append(transform[:3, 3].copy())
                rotation = np.eye(4)
                rotation[:3, :3] = _axis_angle(axis, next(angles))
                transform = transform @ rotation
        return transform, axes, origins

    def _matrix(self, joints_deg):
        return self._frames(joints_deg)[0]

    def fk(self, joints_deg):
        matrix = self._matrix(joints_deg)
        return sapien.Pose(matrix[:3, 3], mat2quat(matrix[:3, :3]))

    def grasp_center(self, joints_deg):
        matrix = self._matrix(joints_deg)
        return matrix[:3, 3] + matrix[:3, :3] @ GRASP_OFFSET

    @staticmethod
    def _error(current, target):
        rotation = target[:3, :3] @ current[:3, :3].T
        angle = np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))
        if angle < 1e-9:
            spin = np.zeros(3)
        elif angle > np.pi - 1e-6:
            # Half-turn: recover the axis from the symmetric part.
            spin = angle * np.sqrt(np.clip((np.diag(rotation) + 1) / 2, 0, None))
        else:
            spin = angle / (2 * np.sin(angle)) * np.array([rotation[2, 1] - rotation[1, 2],
                                                           rotation[0, 2] - rotation[2, 0],
                                                           rotation[1, 0] - rotation[0, 1]])
        return np.r_[target[:3, 3] - current[:3, 3], spin]

    def _solve(self, target, q):
        weight = np.r_[np.ones(3), np.full(3, ROTATION_WEIGHT_M)]
        for _ in range(100):
            current, axes, origins = self._frames(q)
            error = self._error(current, target)
            if np.linalg.norm(error[:3]) < 1e-5 and np.linalg.norm(error[3:]) < 1e-4:
                break
            jacobian = np.empty((6, 5))
            for i, (axis, origin) in enumerate(zip(axes, origins)):
                jacobian[:3, i] = np.cross(axis, current[:3, 3] - origin)
                jacobian[3:, i] = axis
            jw, ew = jacobian * weight[:, None], error * weight
            delta = jw.T @ np.linalg.solve(jw @ jw.T + 1e-6 * np.eye(6), ew)
            q = q + np.clip(np.rad2deg(delta), -20, 20)
            if np.max(np.abs(delta)) < 1e-7:   # as near as it gets: out of reach
                break
        return q

    def ik(self, pose, seed_deg, tolerance=2e-3):
        """Five joint angles (degrees) reaching ``pose``, or None when unreachable."""
        target = pose.to_transformation_matrix()
        q = self._solve(target, np.asarray(seed_deg[:5], dtype=float))
        # Bring revolute solutions into the drive range when a full turn makes them fit.
        q = (q + 180) % 360 - 180
        for i in range(5):
            for shift in (-360.0, 360.0):
                if not self.limits[i, 0] <= q[i] <= self.limits[i, 1] and \
                        self.limits[i, 0] <= q[i] + shift <= self.limits[i, 1]:
                    q[i] += shift
        if np.any(q < self.limits[:, 0]) or np.any(q > self.limits[:, 1]):
            return None
        reached = self._matrix(q)
        if np.linalg.norm(reached[:3, 3] - target[:3, 3]) > tolerance:
            return None
        rotation_error = reached[:3, :3].T @ target[:3, :3]
        if np.arccos(np.clip((np.trace(rotation_error) - 1) / 2, -1, 1)) > 0.05:
            return None
        return q
