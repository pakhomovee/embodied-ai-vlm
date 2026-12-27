"""Forward kinematics for the five SO101 revolute joints and fixed tip."""
from pathlib import Path
from xml.etree import ElementTree
import numpy as np
from scipy.spatial.transform import Rotation

URDF = Path(__file__).resolve().parents[1] / "guidance/track1_details/track1_reference_scripts/assets/SO101/so101.urdf"
NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


class RobotKinematics:
    def __init__(self):
        robot = ElementTree.parse(URDF)
        self.origins = []
        for name in (*NAMES, "gripper_frame_joint"):
            origin = robot.find(f"./joint[@name='{name}']/origin")
            transform = np.eye(4)
            transform[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
            rpy = np.fromstring(origin.get("rpy"), sep=" ")
            transform[:3, :3] = Rotation.from_euler("xyz", rpy).as_matrix()
            self.origins.append(transform)

    def forward_kinematics(self, degrees):
        pose = np.eye(4)
        # All five joint axes in this URDF are local +Z.
        for origin, rotation in zip(self.origins, Rotation.from_euler("z", degrees[:, None], degrees=True).as_matrix()):
            pose = pose @ origin
            pose[:3, :3] = pose[:3, :3] @ rotation
        return pose @ self.origins[-1]
