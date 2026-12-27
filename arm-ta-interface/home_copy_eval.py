"""Single-step adapter for the opt-in Home Copy console. Does not open hardware."""

from dataclasses import dataclass

import numpy as np

from joint_units import degrees_to_normalized, normalized_to_degrees
from so101.policy.scripted.home_follower import station_policy
from so101.policy.scripted.home_robust import MAX_AGE, StopMotion
from so101.policy.scripted.home_station import rgb_view
from so101.simulator.home_copy import START

PROMPT = "copy the reference tower"
SIDE = "right_arm"


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


class DummyPolicy:
    def __init__(self, config):
        if config.policy_type != "single_arm":
            raise ValueError("Home Copy uses the right follower only")
        self.normalized = False
        self.scale = None

    def reset(self):
        self.controller = station_policy()
        self.scale = None
        self.reported = 0

    def enable_normalized(self):
        self.normalized = True

    def set_normalized_scales(self, scales):
        scale = np.asarray(scales[SIDE], float)
        if (scale.shape != (6,) or not np.isfinite(scale).all() or (scale <= 0).any()
                or scale[5] != 1.):
            raise StopMotion("Invalid right follower calibration")
        self.scale = scale

    def get_action(self, obs):
        if obs["prompt"] != PROMPT:
            raise StopMotion("Launch the console with --home-copy")
        state = obs["state"][SIDE]
        if self.normalized:
            if self.scale is None:
                raise StopMotion("Missing right follower calibration")
            state = normalized_to_degrees(state, self.scale)
        frames = obs["images"]
        if self.controller.last is None:
            if np.any(abs(np.asarray(state) - START) > [6, 6, 6, 6, 6, 8]):
                raise StopMotion("Check the Home Copy starting pose")
            if any(not 0 <= frames["t"] - frames[key] <= MAX_AGE for key in ("front_t", "wrist_t")):
                raise StopMotion("Waiting for fresh frames. Retry readiness")
            if (self.controller.phone.registered_view(frames["front"]) is None
                    or rgb_view(frames["wrist"], ((640, 480),)) is None):
                raise StopMotion("Check the five phone marks and wrist feed before starting")
        action = self.controller.act(dict(state=state, phone=frames["front"], wrist=frames["wrist"],
                                          phone_t=frames["front_t"], wrist_t=frames["wrist_t"], t=frames["t"]))
        if self.normalized:
            if np.any(abs(action[:5]) > 100 * self.scale[:5]):
                raise StopMotion("Target beyond calibrated encoder travel")
            return degrees_to_normalized(action, self.scale)
        return action
