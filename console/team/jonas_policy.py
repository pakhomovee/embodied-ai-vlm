"""Jonas's CPU routines behind the degree-mode TA policy interface."""
from dataclasses import dataclass
import json
from math import isfinite
from time import monotonic

import cv2
import numpy as np
from greenlet import greenlet, getcurrent

from console.mt06_b import calibrate as cal
from console.team.common import DegreePolicy, ta_profile, task_for
from console.team.jonas.geometry import FollowerKinematics
from console.team.jonas.profile import GEOMETRY, nominal_root, read_manual
from console.team.jonas.tasks import locate, run
from console.team.jonas.vision import View

LOW = np.array([-109, -99, -96, -94, -156])
HIGH = np.array([109, 99, 96, 94, 162])


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


class Real:
    hz = 30

    def __init__(self, task, profile, observation, manual_profile=None):
        motion = json.loads(GEOMETRY.with_name("motion.json").read_text())
        self.arm_speed_multiplier = motion["arm_speed_multiplier"]
        if (type(self.arm_speed_multiplier) not in (int, float)
                or not isfinite(self.arm_speed_multiplier) or self.arm_speed_multiplier <= 0):
            raise ValueError("arm_speed_multiplier must be a positive finite number")
        self.geometry = json.loads(GEOMETRY.read_text())[task]
        self.sides = ("left", "right") if task == "sort" else ("right",)
        self.base, self.bias, self.commands = {}, {}, {}
        self.observation = observation
        self.front_pose = np.eye(4)
        pose = profile.front_pose
        self.front_pose[:3, 3] = pose[:3] / 1000
        self.front_pose[:3, :3] = cv2.Rodrigues(pose[3:])[0]
        self.intrinsic = np.array(self.geometry["K"])
        pixels = np.indices((480, 640)).reshape(2, -1)[::-1].T
        rays = np.c_[(pixels - self.intrinsic[:2, 2]) / self.intrinsic.diagonal()[:2], np.ones(len(pixels))]
        world = pose[:3] + np.einsum("ni,ij->nj", rays, cal.rotation(pose))
        self.grid = cal.project(world, pose).astype(np.float32).reshape(480, 640, 2)
        for side in self.sides:
            model = profile.wrists[side]
            g = self.geometry[side]
            self.bias[side] = np.array(model["joint_delta_deg"])
            # Geometry already contains the archive root shift. Replace it with
            # the fitted absolute root using the calibration tool's nominal base.
            root = np.eye(4)
            root[:3, 3] = nominal_root(side)
            self.base[side] = np.array(model["root_delta_world_mm"]) / 1000
            g["root"] = root
            tip = root @ FollowerKinematics().forward_kinematics(self.bias[side])
            tip[:3, 3] += self.base[side]
            center, axes = cal.wrist_pose(np.zeros(5), side, model)
            eye = np.eye(4)
            eye[:3, :3] = axes @ cal.CV_FROM_SIM
            eye[:3, 3] = center / 1000
            g["mount"] = np.linalg.solve(tip, eye)
            # Recover the physical wrist mount from the original optical fit
            # before applying the operator's corrected arm geometry.
            if manual_profile is not None:
                self.bias[side], measured_root = read_manual(manual_profile, side)
                self.base[side] = measured_root - root[:3, 3]
            f = model["wrist_focal_px"]
            g["K"] = [[f, 0, 320], [0, f, 240], [0, 0, 1]]
            limits = np.array(g["limits"])
            limits[:5, 0] = np.maximum(limits[:5, 0], np.deg2rad(LOW + self.bias[side] + 0.01))
            limits[:5, 1] = np.minimum(limits[:5, 1], np.deg2rad(HIGH + self.bias[side] - 0.01))
            g["limits"] = limits
            self.commands[side] = np.array(observation["state"][side + "_arm"], float)

    def read(self, side):
        state = self.observation["state"][side + "_arm"]
        low, high = self.geometry[side]["jaw"]
        return np.r_[np.deg2rad(state[:5] + self.bias[side]), low + (high - low) * state[5] / 100]

    def view(self, side):
        images = self.observation["images"]
        if side == "front":
            rgb = cv2.remap(images["front"], self.grid, None, cv2.INTER_LINEAR)
            return View(rgb, self.intrinsic, self.front_pose)
        key = side + "_wrist" if len(self.sides) == 2 else "wrist"
        return View(images[key], np.array(self.geometry[side]["K"]), np.eye(4))

    def stride(self, step):
        return self.arm_speed_multiplier * min(step * 8, np.deg2rad(1.5))

    def hold(self, side, seconds):
        end = monotonic() + seconds
        while monotonic() < end:
            self.step(side)

    def step(self, side, q=None, jaw=None):
        target = self.commands[side]
        if q is not None:
            angles = np.rad2deg(q) - self.bias[side]
            if not np.all((LOW <= angles) & (angles <= HIGH)):
                raise RuntimeError("Target outside follower limits")
            target[:5] = angles
        if jaw is not None:
            low, high = self.geometry[side]["jaw"]
            target[5] = np.clip(100 * (jaw - low) / (high - low), 0, 100)
        for name, command in self.commands.items():
            measured = self.observation["state"][name + "_arm"]
            if (
                not np.isfinite(command).all()
                or np.max(abs(command[:5] - measured[:5])) > 8
            ):
                raise RuntimeError("Follower tracking error")
        # Suspend the synchronous motion routine until the console's next cycle.
        self.observation = getcurrent().parent.switch(
            np.concatenate(list(self.commands.values()))
        )


class DummyPolicy(DegreePolicy):
    def __init__(self, config, *, manual_profile=None):
        self.manual_profile = manual_profile
        self.alignment_path = getattr(config, "alignment", None)
        self.mode = config.policy_type
        self.reset()

    def reset(self):
        self.worker = None
        self.io = None

    def routine(self):
        run(self.io, self.task, "red", "auto")
        return np.concatenate(list(self.io.commands.values()))

    def get_action(self, observation):
        task = task_for(observation["prompt"], self.mode)
        if self.io is None:
            self.task = task
            self.io = Real(task, ta_profile(task, self.alignment_path), observation, self.manual_profile)
            for color in (("red",) if task == "lift" else ("red", "green")):
                locate(self.io, color, "middle" if task == "sort" else "right")
            self.worker = greenlet(self.routine)
            return np.concatenate(list(self.io.commands.values()))
        if task != self.task:
            raise ValueError("Reset the policy before changing tasks.")
        self.io.observation = observation
        if self.worker.dead:
            return np.concatenate(list(self.io.commands.values()))
        if not self.worker:
            return self.worker.switch()
        return self.worker.switch(observation)
