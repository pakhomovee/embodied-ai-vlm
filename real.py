"""Track 1 console entry point. One absolute target per fresh observation."""

from dataclasses import dataclass
import json
import os
from time import monotonic
import cv2
import numpy as np
from greenlet import greenlet, getcurrent
from backend import Backend
from tasks import run
from vision import View
from calibration.manual import LOW, HIGH, Panel


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


class Real(Backend):
    hz = 30

    def __init__(self, task, profile, observation):
        super().__init__(task, "real", profile)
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
            return View(rgb, k, np.array(g["front"]))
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


class DummyPolicy:
    def __init__(self, config):
        self.options = json.loads(os.environ["TRACK1"])
        self.dual = config.policy_type == "dual_arm"
        self.panel = None
        self.reset()

    def reset(self):
        if self.panel:
            self.panel.close()
        self.panel = None
        self.worker = None
        self.finished = False

    def routine(self, obs):
        o = self.options
        io = Real(o["task"], o["profile"], obs)
        run(io, o["task"], o["color"], o["mode"])
        self.finished = True
        return np.concatenate(list(io.commands.values()))

    def get_action(self, obs):
        if self.worker is None:
            # Readiness checks never start the motion sequence or open a panel.
            self.worker = greenlet(self.routine)
            self.hold = np.concatenate(
                [
                    obs["state"][s + "_arm"]
                    for s in (("left", "right") if self.dual else ("right",))
                ]
            ).astype(float)
            return self.hold.copy()
        if self.options["task"] == "manual":
            side = self.options["side"]
            q = np.array(obs["state"][side + "_arm"][:5], float)
            if self.panel is None:
                self.panel = Panel(q, "real")
            offset = 6 if self.dual and side == "right" else 0
            self.hold[offset : offset + 5] = self.panel.step(q)
            return self.hold.copy()
        if not self.finished:
            self.hold = self.worker.switch(obs)
        return self.hold.copy()

    get_actions = get_action
