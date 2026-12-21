"""The home CPU Lift/Stack trajectory in a calibrated TA right-arm frame."""
from pathlib import Path
import os

import cv2
import numpy as np
from joint_units import SINGLE_LIMITS_DEG

from console.mt06_b.calibrate import Alignment
from console.team.common import DegreePolicy, task_for
from scripts import home_cpu_lift as cpu
from scripts.home_cpu_lift import DummyPolicyConfig


class DummyPolicy(DegreePolicy):
    def __init__(self, config):
        if config.policy_type != "single_arm":
            raise ValueError("The CPU trajectory supports Lift and Stack.")
        self.config = config
        self.profile = Alignment(Path(getattr(config, "alignment", None) or os.environ["SO101_ALIGNMENT"]).expanduser())
        if self.profile.front_pose is None or "right" not in self.profile.wrists:
            raise ValueError("Export a calibration with a front pose and right wrist fit.")
        model = self.profile.wrists["right"]
        self.offset = np.r_[model["joint_delta_deg"], 0.]
        self.root_shift = model["root_delta_world_mm"]
        self.reset()

    def reset(self):
        self.policy = cpu.DummyPolicy(self.config)
        self.policy.camera_center = self.profile.front_pose[:3] - cpu.front.HOME_ORIGIN
        self.policy.limits = SINGLE_LIMITS_DEG[:5].T + self.offset[:5]
        self.finished = False

    def get_action(self, observation):
        task = task_for(observation["prompt"], self.config.policy_type)
        if not self.profile.station and self.profile.task != task:
            raise ValueError(f"Expected a calibration for {task}")
        q = observation["state"]["right_arm"]
        if self.finished:
            return self.last_target.copy()
        grid = self.profile.single if self.profile.station else self.profile.front
        rgb = cv2.remap(observation["images"]["front"], grid, None, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        fitted = q + self.offset
        token = cpu.ROOT_SHIFT_MM.set(self.root_shift)
        try:
            target = self.policy.get_action({
                "images": {"front": rgb}, "state": {"right_arm": fitted, "arm": fitted},
                "prompt": cpu.STACK_PROMPT if task == "stack" else "lift the cube",
            })
            self.last_target = target - self.offset
        except cpu.HoldComplete:
            self.finished = True
        finally:
            cpu.ROOT_SHIFT_MM.reset(token)
        return self.last_target.copy()
