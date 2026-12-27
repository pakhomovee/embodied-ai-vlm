"""The home follower's calibration and a single-step policy interface. No hardware I/O."""
import json
from pathlib import Path

import numpy as np
import sapien

from so101.simulator.home_copy import PILOT, ROOT

from .home_robust import RobustHomeCopyPolicy
from .kinematics import ArmKinematics

STATION = ROOT / "arm-ta-interface"
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


def station_calibration(folder=STATION):
    """Load the registered home arm and phone from the console's calibration files."""
    folder = Path(folder)
    layout = json.loads((folder / "configs/phone_layout.json").read_text())
    geometry = json.loads((folder / "scripted_policy/geometry.json").read_text())["stack"]["right"]
    root = np.asarray(geometry["root"], float)
    if (root.shape != (4, 4) or not np.allclose(root[2:, :3], [[0, 0, 1], [0, 0, 0]])
            or not np.allclose(root[:3, :3].T @ root[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(root[:3, :3]) < 0 or not np.linalg.norm(root[:3, 3]) < .1):
        raise ValueError("Invalid arm base registration")
    bias = np.array(PILOT["joint_delta_deg"])
    limits = np.rad2deg(np.array(geometry["limits"][:5])) - bias[:, None]
    kin = ArmKinematics(sapien.Pose(root), limits, ARM_JOINTS, offset_deg=bias)
    return kin, layout


def station_policy(folder=STATION, *, step_deg=1.5, trace=None):
    """Fresh instance per trial. Input and output use follower degrees and jaw percent."""
    kin, layout = station_calibration(folder)
    return RobustHomeCopyPolicy(kin, trace=trace, wrist_mount=PILOT["gripper_from_opencv_camera_mm"],
                                layout=layout, step_deg=step_deg)
