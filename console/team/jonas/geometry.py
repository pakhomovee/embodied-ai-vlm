"""Jonas's solver needs only FK. Use the same SO-101 URDF chain as Luca."""
import numpy as np
from so101.policy.scripted.kinematics import _axis_angle, default_urdf, urdf_chain


class FollowerKinematics:
    def __init__(self):
        self.chain = urdf_chain(default_urdf())

    def forward_kinematics(self, degrees):
        angles = iter(np.deg2rad(degrees[:5]))
        transform = np.eye(4)
        for _, kind, origin, axis in self.chain:
            transform = transform @ origin
            if kind != "fixed":
                transform[:3, :3] = transform[:3, :3] @ _axis_angle(axis, next(angles))
        return transform
