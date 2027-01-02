"""Luca's wall policy on the home station, degrees and native RGB."""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2 as cv
import numpy as np
import sapien

from src.so101.policy.scripted.home_wall import HomeWallPolicy
from src.so101.policy.scripted.kinematics import ArmKinematics
from src.so101.simulator.home_copy import PILOT, phone_pose

CAL = json.loads((Path(__file__).parent / "configs/wall.json").read_text())
PHONE = np.array(CAL["phone_to_pilot"])
K = np.array(PILOT["wrist_K"])
D = np.array(PILOT["wrist_D"])
TRANSLATION_MM = np.array(CAL["wrist_translation_mm"])
ROTATION_DEG = np.array(CAL["wrist_rotation_deg"])
DEPTH_MM = CAL["wrist_depth_mm"]


@lru_cache(maxsize=1)
def wrist_map():
    """Sample the physical camera at the rays for the simulator's grasp region."""
    pixels = np.indices((480, 640), np.float32)[::-1].transpose(1, 2, 0).copy()
    uv = cv.undistortPoints(pixels.reshape(-1, 1, 2), K, D).reshape(-1, 2)
    rays = np.column_stack((uv, np.ones(len(uv))))
    rotation = cv.Rodrigues(np.deg2rad(ROTATION_DEG))[0]
    points = np.einsum("ni,ij->nj", DEPTH_MM * rays - TRANSLATION_MM, rotation)
    source = cv.projectPoints(points, np.zeros(3), np.zeros(3), K, D)[0]
    if not np.isfinite(source).all():
        raise ValueError("Invalid wrist rectification map")
    return source.reshape(480, 640, 2).astype(np.float32)


def align_wrist(frame):
    if frame.shape[:2] != (480, 640):
        raise ValueError("Wall wrist calibration requires 640x480 USB frames")
    return cv.remap(frame, wrist_map(), None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)


@dataclass
class DummyPolicyConfig:
    policy_type: str


class Views(dict):
    def __init__(self, obs, mask):
        super().__init__(state=obs['state']['right_arm'])
        self.images, self.mask = obs['images'], mask

    def __missing__(self, key):
        if key == 'phone':
            image = self.images['front']
            if image.shape != (720, 1280, 3):
                raise ValueError('Wall needs the native 1280x720 overhead view')
            image = cv.warpAffine(image, PHONE[:2], (1280, 720))
            # Recover desaturated blue side faces before fitting silhouettes.
            hsv = cv.cvtColor(image, cv.COLOR_RGB2HSV)
            blue = (hsv[:, :, 0] >= 98) & (hsv[:, :, 0] <= 128)
            hsv[:, :, 1][blue] = cv.convertScaleAbs(hsv[:, :, 1], alpha=CAL["phone_blue_saturation"])[blue]
            image[blue] = cv.cvtColor(hsv, cv.COLOR_HSV2RGB)[blue]
            cv.rectangle(image, *self.mask, (0, 0, 0), -1)
        elif key == 'wrist':
            image = align_wrist(self.images['wrist'])
            # The USB feed washes out yellow faces in the reading poses.
            hsv = cv.cvtColor(image, cv.COLOR_RGB2HSV)
            hsv[:, :, 1] = cv.convertScaleAbs(hsv[:, :, 1], alpha=CAL["wrist_saturation"])
            image = cv.cvtColor(hsv, cv.COLOR_HSV2RGB)
        else:
            raise KeyError(key)
        self[key] = image
        return image


class PhysicalWallPolicy(HomeWallPolicy):
    repair_offset_m = .006
    repair_turn_rad = np.deg2rad(12)
    repair_gap_m = .006
    repair_attempts = 1


class DummyPolicy:
    def __init__(self, config):
        base = np.array(CAL["table_from_nominal_m"]) @ np.array(CAL["base"])
        kin = ArmKinematics(sapien.Pose(base), CAL["limits"], CAL["names"], offset_deg=CAL["offset"])
        self.wall = PhysicalWallPolicy(kin, lambda msg: print("Wall:", msg, flush=True), CAL["mount"])
        print(f"Wall repair limits: {self.wall.repair_offset_m*1000:g} mm, "
              f"{np.rad2deg(self.wall.repair_turn_rad):g} deg, {self.wall.repair_gap_m*1000:g} mm gap, "
              f"{self.wall.repair_attempts} attempt per column and level", flush=True)
        # Residual projection offset at the three wall-reading poses, in
        # rectified 640x480 wrist pixels. Keep the shared camera map intact.
        self.wall.wrist.k[:2, 2] += CAL["wall_projection_px"]
        self.wall.phone.pose = phone_pose(PILOT)
        self.wall.phone.k = np.array(PILOT['phone_K'])
        uv = self.wall.phone.project([[x,y,z] for x in (.343, .401) for y in (-.08, .08) for z in (0, .235)])
        self.mask = (np.floor(uv.min(0)).astype(int), np.ceil(uv.max(0)).astype(int))
        self.done = False
        self.message = ''

    def enable_normalized(self):
        raise ValueError('Wall requires degree mode')

    def get_action(self, obs):
        before = len(self.wall.log)
        action = self.wall.act(Views(obs, self.mask))
        if not np.isfinite(action).all():
            raise ValueError('Non-finite wall target')
        for msg in self.wall.log[before:]:
            print('Wall:', msg, flush=True)
        self.done = self.wall.done
        if self.done:
            self.message = self.wall.log[-1] if self.wall.log else 'Controller stopped'
        return action
