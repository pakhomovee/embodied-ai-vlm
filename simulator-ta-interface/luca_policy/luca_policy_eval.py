"""Luca's RGB Lift, Stack and Sort experts for the TA v2 policy file loader."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parents[1]
# The simulator already loaded its bundled so101 package, which has no policy
# subpackage. Import the experts from the checkout without replacing that package.
sys.path[:0] = [str(HERE.parent), str(HERE), str(HERE / "src")]
try:
    from scripted_policy.calibration import fallback_scales
    from so101.config import compose_run
    from src.so101.policy.scripted.expert import EXPERTS
    from src.so101.policy.scripted.world import CameraWorld
finally:
    del sys.path[:3]

TASKS = {
    "lift the cube": "lift",
    "lift up the red cube": "lift",
    "stack the red cube on the green cube": "stack",
    "sort the cubes by color": "sort",
}


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


class DummyPolicy:
    def __init__(self, config):
        self.sides = {"single_arm": ("right_arm",), "dual_arm": ("left_arm", "right_arm")}[config.policy_type]
        self.scales = None
        self.reset()

    def reset(self):
        self.expert = None
        self.task = None

    def enable_normalized(self):
        self.scales = {}

    def set_normalized_scales(self, scales):
        self.scales = {}
        for side in self.sides:
            scale = np.asarray(scales[side], float)
            if scale.shape != (6,) or not np.isfinite(scale).all() or min(scale) <= 0 or scale[5] != 1:
                raise ValueError(f"Invalid calibration scale for {side}")
            self.scales[side] = scale.copy()

    def make_world(self, task, obs, roles):
        cfg = compose_run(task + "_env", ["setup=station_8490"])
        return CameraWorld(cfg, roles=roles)

    def predict(self, obs):
        return self.expert.act(obs)

    def get_action(self, observation):
        prompt = observation["prompt"].strip().lower().rstrip(".")
        task = TASKS.get(prompt)
        if task is None or (task == "sort") != (len(self.sides) == 2):
            raise ValueError(f"Unsupported task or arm configuration: {prompt!r}")
        if self.task and task != self.task:
            raise ValueError("Reset before changing tasks")
        if self.scales == {}:
            # The stock console skips calibration scales for Lift.
            if task != "lift":
                raise ValueError("Missing normalized calibration scales")
            self.set_normalized_scales({"right_arm": fallback_scales("right_arm")})
        state = {}
        for side in self.sides:
            q = np.asarray(observation["state"][side], float)
            if q.shape != (6,) or not np.isfinite(q).all():
                raise ValueError(f"Invalid measured state for {side}")
            state[side] = q if self.scales is None else q * self.scales[side]
        obs = {**observation, "state": state}
        if self.expert is None:
            roles = ("red",) if task == "lift" else ("red", "green")
            world = self.make_world(task, obs, roles)
            world.observe(obs)
            for role in roles:
                world.cube(role)  # Fail readiness if a required cube is missing.
            expert = EXPERTS[task]()
            expert.reset(world)
            self.task, self.expert = task, expert
        action = self.predict(obs)
        if self.scales is None:
            return action
        return action / np.concatenate([self.scales[side] for side in self.sides])
