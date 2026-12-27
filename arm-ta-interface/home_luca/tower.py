"""Home Copy task for the home Luca policy. No serial or camera I/O."""
import numpy as np

from joint_units import degrees_to_normalized, normalized_to_degrees
from src.so101.policy.scripted.home_follower import station_policy
from src.so101.policy.scripted.home_robust import MAX_AGE, StopMotion
from src.so101.policy.scripted.home_station import rgb_view
from src.so101.simulator.home_copy import START

PROMPT = "copy the reference tower"
SIDE = "right_arm"


class Tower:
    def __init__(self, scales):
        self.controller = station_policy()
        self.reported = 0
        self.scale = None if scales is None else scales[SIDE].copy()
        if self.scale is not None:
            self.controller.constrain_travel(100 * self.scale[:5])
        self.ready = False

    def action(self, obs):
        raw = np.asarray(obs["state"][SIDE], float)
        if raw.shape != (6,) or not np.isfinite(raw).all():
            raise StopMotion("Invalid right follower reading")
        state = raw if self.scale is None else normalized_to_degrees(raw, self.scale)
        frames = obs["images"]
        if not self.ready:
            if np.any(abs(state - START) > [6, 6, 6, 6, 6, 8]):
                raise StopMotion("Check the Tower starting pose")
            if any(not 0 <= frames["t"] - frames[key] <= MAX_AGE for key in ("front_t", "wrist_t")):
                raise StopMotion("Waiting for fresh frames. Retry readiness")
            if (self.controller.phone.registered_view(frames["front"]) is None
                    or rgb_view(frames["wrist"], ((640, 480),)) is None):
                raise StopMotion("Check the five phone marks and wrist feed before starting")
            self.ready = True
            return raw.copy()  # Readiness must not advance the plan.
        action = self.controller.act(dict(state=state, phone=frames["front"], wrist=frames["wrist"],
                                          phone_t=frames["front_t"], wrist_t=frames["wrist_t"], t=frames["t"]))
        if self.scale is None:
            return action
        if np.any(abs(action[:5]) > 100 * self.scale[:5]):
            raise StopMotion("Target beyond calibrated encoder travel")
        return degrees_to_normalized(action, self.scale)
