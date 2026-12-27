"""Track 1 console entry point. One absolute target per fresh observation."""

from dataclasses import dataclass
import cv2
import numpy as np
from greenlet import greenlet, getcurrent
from .backend import Backend
from .calibration import fallback_scales
from .tasks import run
from .vision import View

TRACKING_LIMIT = 8
LOW = np.array([-109, -99, -96, -94, -156])
HIGH = np.array([109, 99, 96, 94, 162])


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


class Real(Backend):
    hz = 30

    def __init__(self, task, profile, observation):
        super().__init__(task, profile)
        for side in self.sides:
            limits = np.array(self.geometry[side]["limits"])
            limits[:5, 0] = np.maximum(
                limits[:5, 0], np.deg2rad(LOW + self.bias[side] + 0.01)
            )
            limits[:5, 1] = np.minimum(
                limits[:5, 1], np.deg2rad(HIGH + self.bias[side] - 0.01)
            )
            self.geometry[side]["limits"] = limits
        self.observation = observation
        self.commands = {
            s: np.array(observation["state"][s + "_arm"], float) for s in self.sides
        }

    def read(self, side):
        state = np.asarray(self.observation["state"][side + "_arm"], float)
        low, high = self.geometry[side]["jaw"]
        return np.r_[
            np.deg2rad(state[:5] + self.bias[side]), low + (high - low) * state[5] / 100
        ]

    def view(self, side):
        images = self.observation["images"]
        if side == "front":
            g = self.geometry
            k = np.array(g["K"])
            rgb = cv2.undistort(
                images["front"], np.array(g["raw"]), np.array(g["dist"]), None, k
            )
            # The resized phone feed includes shadows and partially shaded side faces.
            return View(rgb, k, np.array(g["front"]), silhouette_error_px=2.1)
        key = side + "_wrist" if len(self.sides) == 2 else "wrist"
        camera = self.geometry[side]
        k = np.array(camera["K"])
        rgb = images[key]
        if "dist" in camera:
            rgb = cv2.undistort(rgb, k, np.array(camera["dist"]), None, k)
        return View(rgb, k, np.eye(4))

    def stride(self, step):
        return self.arm_speed_multiplier * min(step * 8, np.deg2rad(1.5))

    def step(self, side, q=None, jaw=None):
        target = self.commands[side]
        if q is not None:
            angles = np.rad2deg(q) - self.bias[side]
            if not np.all((LOW <= angles) & (angles <= HIGH)):
                raise RuntimeError("Target outside follower limits")
            # A planned waypoint can be too far ahead even when the last
            # command is tracking normally. Wait at most one second for it.
            for _ in range(self.hz):
                measured = self.observation["state"][side + "_arm"]
                if np.max(abs(angles - measured[:5])) <= TRACKING_LIMIT:
                    break
                self._send_checked()
            target[:5] = angles
        if jaw is not None:
            low, high = self.geometry[side]["jaw"]
            target[5] = np.clip(100 * (jaw - low) / (high - low), 0, 100)
        self._send_checked()

    def _send_checked(self):
        for name, command in self.commands.items():
            measured = self.observation["state"][name + "_arm"]
            if not np.isfinite(command).all() or not np.isfinite(measured).all():
                raise RuntimeError(f"Non-finite {name} arm target {command} or reading {measured}")
            errors = abs(command[:5] - measured[:5])
            if errors.max() > TRACKING_LIMIT:
                joints = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
                details = ", ".join(
                    f"{joints[i]} off by {errors[i]:.3f}° "
                    f"(target {command[i]:.3f}°, measured {measured[i]:.3f}°)"
                    for i in np.flatnonzero(errors > TRACKING_LIMIT)
                )
                raise RuntimeError(f"Follower tracking error on {name} arm (limit {TRACKING_LIMIT}°): {details}")
        # Suspend the synchronous motion routine until the console's next cycle.
        self.observation = getcurrent().parent.switch(
            np.concatenate(list(self.commands.values()))
        )


TASKS = {
    "lift the cube": "lift",
    "stack the red cube on the green cube": "stack",
    "sort the cubes by color": "sort",
}


class DummyPolicy:
    def __init__(self, config):
        self.scales = None
        self.dual = config.policy_type == "dual_arm"
        self.reset()

    def reset(self):
        self.worker = None

    def enable_normalized(self):
        self.scales = {}

    def set_normalized_scales(self, scales):
        self.scales = dict(scales)

    def routine(self, obs):
        io = Real(self.task, "default", obs)
        run(io, self.task, "red", "auto")
        return np.concatenate(list(io.commands.values()))

    def get_action(self, obs):
        sides = ("left_arm", "right_arm") if self.dual else ("right_arm",)
        if self.scales is not None:
            for side in sides:
                if side not in self.scales:
                    self.scales[side] = fallback_scales(side)
            # Keep kinematics and tracking checks in degrees. Jaw scale is one.
            state = {side: obs["state"][side] * self.scales[side] for side in sides}
            obs = {**obs, "state": state}
        prompt = obs["prompt"].strip().lower().rstrip(".")
        task = TASKS.get(prompt)
        if task is None or (task == "sort") != self.dual:
            raise ValueError(f"Unsupported task or arm configuration: {prompt!r}")
        if self.worker is None:
            self.task = task
            self.worker = greenlet(self.routine)
            self.hold = np.concatenate([obs["state"][side] for side in sides])
        elif self.task != task:
            raise ValueError("Reset before changing tasks.")
        elif not self.worker.dead:
            self.hold = self.worker.switch(obs)
        if self.scales:
            scale = np.concatenate([self.scales[side] for side in sides])
            return np.clip(self.hold / scale, -100, 100)
        return self.hold.copy()

    get_actions = get_action
