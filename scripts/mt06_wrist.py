"""Reproduce the nominal left wrist optic used for MT-06 training."""

import xml.etree.ElementTree as ET

import cv2 as cv
import numpy as np

from scripts.lift_reset_path import _origin
from scripts.verify_follower_pose import OPTICAL, URDF, transform


def training_view(lens):
    # Training branch 888a77f7, simulator/station.py::_left_camera.
    # The camera joint has a fixed origin in metres. _origin returns mm.
    joint = ET.parse(URDF).find("joint[@name='gripper_camera_joint']/origin")
    turn = transform(np.diag([-1., -1., 1.]), [0, 0, 0])
    aim = cv.Rodrigues(np.deg2rad([0., 18., -13.]))[0]
    optical = turn @ _origin(joint) @ transform(aim @ OPTICAL, [0, 0, 0])
    w, h = lens["size"]
    f = h / (2 * np.tan(np.deg2rad(50.) / 2))
    k = np.array([[f, 0, (w - 1) / 2], [0, f, (h - 1) / 2], [0, 0, 1]])
    return optical, k
