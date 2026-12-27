"""Registered home follower calibration and single-step policy. No hardware I/O."""
import json
from pathlib import Path

import numpy as np
import sapien

from ...simulator.home_copy import COPY, PILOT, ROOT
from ...simulator.wrist import OPTICAL
from .home_robust import RobustHomeCopyPolicy
from .kinematics import ArmKinematics

STATION = ROOT / "arm-ta-interface"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def station_calibration(folder=STATION):
    """Use the same registered base, offsets and physical limits as home Stack."""
    folder = Path(folder)
    layout = json.loads((folder / "configs/phone_layout.json").read_text())
    layout.setdefault("phone_K", PILOT["phone_K"])
    if not np.allclose(layout["copy_xy"], COPY):
        raise ValueError("Unexpected Tower copy site")
    profiles = folder / "scripted_policy"
    geometry = json.loads((profiles / "geometry.json").read_text())["stack"]["right"]
    profile = json.loads((profiles / "default.json").read_text())
    bias = np.array(profile["right_arm"][:5], float)
    delta = np.array(profile["root_delta_world_mm"]["right"], float)
    if (bias.shape != (5,) or not np.all(abs(bias) <= 25)
            or delta.shape != (3,) or not np.all(abs(delta) <= 50)):
        raise ValueError("Invalid right follower calibration")
    root = np.asarray(geometry["root"], float)
    if (root.shape != (4, 4) or not np.allclose(root[2:, :3], [[0, 0, 1], [0, 0, 0]])
            or not np.allclose(root[:3, :3].T @ root[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(root[:3, :3]) < 0 or not np.linalg.norm(root[:3, 3]) < .1):
        raise ValueError("Invalid arm base registration")
    root[:3, 3] += delta / 1000
    limits = np.rad2deg(np.array(geometry["limits"][:5])) - bias[:, None]
    if limits.shape != (5, 2) or not np.isfinite(limits).all() or (np.diff(limits) <= 2).any():
        raise ValueError("Invalid right follower limits")
    kin = ArmKinematics(sapien.Pose(root), limits, ARM_JOINTS, offset_deg=bias)
    return kin, layout


def station_policy(folder=STATION, *, step_deg=1.5, trace=None):
    """Fresh instance per trial. Input and output use follower degrees and jaw percent."""
    kin, layout = station_calibration(folder)
    profiles = Path(folder) / "scripted_policy"
    speed = json.loads((profiles / "motion.json").read_text())["arm_speed_multiplier"]
    if type(speed) not in (int, float) or not np.isfinite(speed) or speed <= 0:
        raise ValueError("Invalid home arm speed")
    wrist = json.loads((profiles / "geometry.json").read_text())["stack"]["right"]
    # Invert fit_home.py's conversion from the gripper link to the tool and optical frames.
    mount = kin.chain[-1][2] @ np.asarray(wrist["mount"], float)
    mount[:3, :3] = mount[:3, :3] @ OPTICAL
    mount[:3, 3] *= 1000
    policy = RobustHomeCopyPolicy(kin, trace=trace, wrist_mount=mount, layout=layout,
                                  step_deg=min(step_deg, 1.5, 1.5 * speed))
    policy.wrist.k = np.asarray(wrist["K"], float)
    policy.wrist.d = np.asarray(wrist["dist"], float)
    if (policy.wrist.k.shape != (3, 3) or policy.wrist.d.shape != (5,)
            or not all(np.isfinite(v).all() for v in (mount, policy.wrist.k, policy.wrist.d))):
        raise ValueError("Invalid wrist calibration")
    return policy
