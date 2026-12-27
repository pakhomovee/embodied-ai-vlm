"""Luca's RGB Lift, Stack and Tower on the registered home SO-101 right follower."""
from pathlib import Path
import sys

import numpy as np
import sapien
from transforms3d.quaternions import mat2quat

HOME = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HOME), str(HOME.parent), str(HOME.parent / "simulator-ta-interface")]
try:
    from home_luca import tower
    from scripted_policy.real import Real, TRACKING_LIMIT
    from scripted_policy.vision import HALF, estimates
    from luca_policy.luca_policy_eval import DummyPolicy as StationPolicy, DummyPolicyConfig
finally:
    del sys.path[:3]


class HomeWorld:
    """Luca's expert contract in table coordinates, using the home silhouette fits."""
    privileged = False
    raise_on_failure = True
    cube_size = 2 * HALF
    initial_lift_inward_m = .005
    diagonal_stack = True
    hold_angular = None
    # Tool-frame displacement from Luca's home-copy grasp calibration, in metres.
    held_offset = np.array([.0112, 0, .0062])

    def __init__(self, task, obs):
        self.io = Real(task, "default", obs)
        self.offsets = self.io.bias
        arm = self.io.geometry["right"]
        self.limits = {"right": np.rad2deg(arm["limits"][:5]) - self.offsets["right"][:, None]}
        root = np.asarray(arm["root"])
        self.base = sapien.Pose(root[:3, 3] + self.io.base["right"], mat2quat(root[:3, :3]))
        self.memory = {}

    def root(self, side):
        return self.base

    def observe(self, observation):
        self.io.observation = observation

    def state(self, side):
        return self.io.observation["state"][side + "_arm"]

    def cube(self, role, refresh=False, top_height=None):
        if refresh or role not in self.memory:
            view = self.io.view("front")
            # Move the silhouette fitter's supporting plane up one cube after stacking.
            height = 0 if top_height is None else top_height - self.cube_size
            view.pose[2, 3] -= height
            low, high = self.io.geometry["zones"]["right"]
            fits = [p for p in estimates(view, role) if np.all(p[:2] >= low) and np.all(p[:2] <= high)]
            if len(fits) != 1:
                raise LookupError(f"Expected one {role} cube in the home area, found {len(fits)}")
            x, y, yaw = fits[0]
            centre = np.array([x, y, height + HALF])
            if role in self.memory and np.linalg.norm(centre[:2] - self.memory[role][0][:2]) > .03:
                raise LookupError(f"{role} cube moved more than 30 mm from its expected position")
            self.memory[role] = centre, [yaw + i * np.pi / 2 for i in range(4)]
        centre, yaws = self.memory[role]
        return centre.copy(), list(yaws)

    def expect(self, role, centre, yaws):
        self.memory[role] = centre, yaws

    def held_cube(self, role):
        return None  # The expert estimates the hidden cube from measured kinematics.

    def holding(self, side, role):
        return self.state(side)[5] > 8  # Home jaw percentage on a 29 mm cube is about 16.


class DummyPolicy(StationPolicy):
    def __init__(self, config):
        if config.policy_type != "single_arm":
            raise ValueError("The home console has only the right follower")
        super().__init__(config)

    def reset(self):
        super().reset()
        self.tower = None
        self.pending = self.previous = None
        self.waited = 0

    def make_world(self, task, obs, roles):
        return HomeWorld(task, obs)

    def get_action(self, observation):
        if self.scales == {}:
            raise ValueError("Home policy requires the follower's calibration scales or degree mode")
        prompt = observation["prompt"].strip().lower().rstrip(".")
        if prompt == tower.PROMPT:
            if self.task not in (None, "tower"):
                raise ValueError("Reset before changing tasks")
            if self.tower is None:
                self.tower = tower.Tower(self.scales)
                self.task = "tower"
            return self.tower.action(observation)
        return super().get_action(observation)

    def predict(self, obs):
        measured = obs["state"]["right_arm"]
        if self.previous is None:
            self.previous = measured.copy()
        if self.pending is None:
            before = len(self.expert.log)
            self.pending = self.expert.act(obs)
            for message in self.expert.log[before:]:
                print("[Luca]", message, flush=True)
        # Like Jonas's controller, wait for the follower before advancing a waypoint.
        if np.max(abs(self.pending[:5] - measured[:5])) > TRACKING_LIMIT:
            if self.waited >= 30 or np.max(abs(self.previous[:5] - measured[:5])) > TRACKING_LIMIT:
                raise RuntimeError(f"Home follower tracking error exceeds {TRACKING_LIMIT} degrees")
            self.waited += 1
            return self.previous.copy()
        self.previous, self.pending = self.pending, None
        self.waited = 0
        return self.previous.copy()
