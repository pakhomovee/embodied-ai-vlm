"""Rebuild the bundled policy's home camera geometry from a saved 1x phone layout."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scripted_policy.kinematics import RobotKinematics

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "simulator-ta-interface" / "src"))
from so101.simulator.wrist import OPTICAL


def registered_root():
    """Map the nominal robot base into the current table frame, in metres."""
    root = np.eye(4)
    root[:3, 3] = [0.02236485, 0, 0.00240026]
    registration = json.loads((HERE / "configs/wrist_registration.json").read_text())
    return np.array(registration["table_from_nominal"]) @ root


def fit(layout):
    cfg = HERE.parent / "configs"
    home = json.loads((cfg / "home_copy.json").read_text())
    refined = json.loads((cfg / "home_copy_refined.json").read_text())
    phone = json.loads((cfg / "home_copy_phone.json").read_text())
    k = np.array(layout.get("phone_K", phone["phone_K"]), dtype=float)
    xy = np.array(layout["mark_centers_xy"], float)
    xyz = np.column_stack((xy, np.zeros(len(xy)))) / 1000
    uv = np.array(layout["mark_centers_uv"], float)
    ok, r, t = cv2.solvePnP(xyz, uv, k, None)
    if not ok:
        raise ValueError("Could not solve the phone pose")
    front = np.eye(4)
    rotation = cv2.Rodrigues(r)[0].T
    front[:3, :3] = rotation @ OPTICAL.T
    front[:3, 3] = -rotation @ t.ravel()
    resize = np.array([640, 480]) / layout["size_px"]
    k[:2] *= resize[:, None]
    k[:2, 2] += (resize - 1) / 2

    camera = np.array(refined["gripper_from_opencv_camera_mm"])
    camera[:3, 3] /= 1000
    camera[:3, :3] = camera[:3, :3] @ OPTICAL.T
    mount = np.linalg.solve(RobotKinematics().origins[-1], camera)
    root = registered_root()
    low = -0.174533 + np.deg2rad(refined["jaw_zero_deg"])
    high = low + np.deg2rad(home["span_ticks"][-1] * 360 / 4095)
    folder = HERE / "scripted_policy"
    geometry = json.loads((folder / "geometry.json").read_text())
    for task in ("lift", "stack"):
        g = geometry[task]
        g.update(front=front.tolist(), K=k.tolist(), raw=k.tolist(), dist=[0.0] * 5)
        g["right"].update(
            root=root.tolist(),
            mount=mount.tolist(),
            K=home["wrist_K"],
            dist=home["wrist_D"],
            jaw=[low, high],
        )
        g["zones"]["right"] = (
            np.array(layout["copy_xy"]) / 1000 + np.array([[-0.16, -0.21], [0.16, 0.21]])
        ).tolist()
        g["zones"]["middle"] = [[0.18, -0.16], [0.28, 0.16]]
    settings = json.loads((folder / "default.json").read_text())
    settings["right_arm"] = refined["joint_delta_deg"] + [0]
    for name, value in (("geometry", geometry), ("default", settings)):
        (folder / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")


if __name__ == "__main__":
    fit(json.loads(Path(sys.argv[1]).read_text()))
