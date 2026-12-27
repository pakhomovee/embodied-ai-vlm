"""Example submission that holds the measured pose."""
from dataclasses import dataclass

import numpy as np


@dataclass
class DummyPolicyConfig:
    policy_type: str


class DummyPolicy:
    def __init__(self, config):
        self.config = config

    def get_actions(self, observation):
        state = observation["state"]
        if self.config.policy_type == "dual_arm":
            return np.concatenate([state["left_arm"], state["right_arm"]])
        return state["right_arm"]
