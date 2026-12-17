"""Degree-mode TA facade for the pinned, normalized π0.5 keyframe release."""
from dataclasses import dataclass
import os
from pathlib import Path
import sys

import cv2
import numpy as np

from console.mt06_b import calibrate as cal
from console.team.common import DegreePolicy, ta_profile, task_for


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


class DummyPolicy(DegreePolicy):
    def __init__(self, config, *, joint_offsets="none", use_station_profile=True):
        if type(use_station_profile) is not bool:
            raise ValueError("pi05.use_station_profile must be true or false")
        if not use_station_profile and joint_offsets != "none":
            raise ValueError("Calibrated π0.5 joint offsets require use_station_profile = true")
        self.use_station_profile = use_station_profile
        self.joint_offsets = joint_offsets
        release = Path(os.environ.get("PI05_RELEASE", Path(__file__).resolve().parents[2] /
                                      "runs/pi05-keyframes")).expanduser().resolve()
        if not (release / "scripts/pi05/keyframes/policy.py").is_file():
            raise ValueError("Install the pinned π0.5 release and set PI05_RELEASE to its root.")
        if str(release) not in sys.path:
            sys.path.insert(0, str(release))
        from scripts.pi05.keyframes.policy import DummyPolicy as Keyframes
        from scripts.pi05.waypoints.policy import OFFSET, SPANS
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("The π0.5 keyframe release needs a CUDA runtime.")

        self.alignment_path = getattr(config, "alignment", None)
        self.mode = config.policy_type
        self.policy = Keyframes(config)
        self.policy.enable_normalized()
        count = 2 if self.mode == "dual_arm" else 1
        self.spans = SPANS[-count:]
        self.prior = OFFSET[-len(self.spans):]
        self.reset()

    def reset(self):
        self.policy.reset()
        self.task = None

    def configure(self, task):
        self.sides = ("left_arm", "right_arm") if task == "sort" else ("right_arm",)
        self.shift = np.zeros_like(self.prior)
        self.profile = None
        if not self.use_station_profile:
            self.task = task
            return

        from scripts.pi05.keyframes.camera import POSES
        from scripts.pi05.waypoints.features import rays

        self.profile = ta_profile(task, self.alignment_path)
        view = "sort_B" if task == "sort" else "single"
        pixels = np.indices((480, 640)).reshape(2, -1)[::-1].T
        x, y, z = POSES[view]
        xy = rays(pixels, task == "sort") * (z - .015) + [x, y]
        plane = np.c_[xy * 1000, np.full(len(xy), 15.)]
        self.grid = cal.project(plane, self.profile.front_pose).astype("f").reshape(480, 640, 2)
        fitted = np.array([self.profile.wrists[s[:-4]]["joint_delta_deg"] for s in self.sides])
        self.shift = fitted - self.prior if self.joint_offsets == "calibrated" else np.zeros_like(fitted)
        self.task = task

    def get_actions(self, observation):
        task = task_for(observation["prompt"], self.mode)
        if self.task is None:
            self.configure(task)
        if task != self.task:
            raise ValueError("Reset the policy before changing tasks.")
        degrees = observation["state"]
        images = dict(observation["images"])
        if self.profile is not None:
            images["front"] = cv2.remap(images["front"], self.grid, None, cv2.INTER_LINEAR)
        state = {}
        for i, side in enumerate(self.sides):
            arm = side.removesuffix("_arm")
            key = arm + "_wrist" if task == "sort" else "wrist"
            if self.profile is not None:
                images[key] = cal.align_wrist(images[key], degrees[side], task, arm,
                                          self.profile.wrists[arm], station=self.profile.station)
            q = np.array(degrees[side], dtype=float)
            q[:5] = (q[:5] + self.shift[i]) / self.spans[i, :5]
            state[side] = q.astype("f")
        state["arm"] = state["right_arm"]
        # The pinned release reads these process settings during locate().
        # Restore them before returning to the console or another submission.
        settings = {"PI05_REGISTER": "0" if self.profile is not None else "1"}
        if self.profile is not None:
            settings["PI05_SORT_VIEW"] = "sort_B"
        previous = {key: os.environ.get(key) for key in settings}
        try:
            os.environ.update(settings)
            chunk = self.policy.get_actions({**observation, "state": state, "images": images})
        finally:
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        if np.shape(chunk) != (8, 6 * len(self.sides)) or not np.isfinite(chunk).all():
            raise ValueError("Expected eight finite targets in TA arm order.")
        rows = np.array(chunk, dtype=float).reshape(8, len(self.sides), 6)
        rows[:, :, :5] = rows[:, :, :5] * self.spans[:, :5] - self.shift
        return rows.reshape(len(rows), -1)
