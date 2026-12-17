"""TA console submission for Jonas's supervised manual panel."""
from weakref import finalize

import numpy as np

from console.team.common import DegreePolicy, ta_profile, task_for
from console.team.jonas.profile import read_manual, seed_manual


class ManualPolicy(DegreePolicy):
    def __init__(self, config, path):
        if path is None or path.suffix != ".json":
            raise ValueError("Set [jonas].manual_profile to a station-local JSON path.")
        self.path = path
        self.mode = config.policy_type
        self.alignment = config.alignment
        self.panel = self.cleanup = None
        self.reset()

    def reset(self):
        if self.cleanup:
            self.cleanup()
        self.panel = self.cleanup = self.hold = None

    def get_action(self, observation):
        from console.team.jonas.manual import Panel
        task = task_for(observation["prompt"], self.mode)
        if task not in ("lift", "sort"):
            raise ValueError("Select Lift for right-arm calibration or Sort for left.")
        side = "left" if task == "sort" else "right"
        state = observation["state"]
        q = np.array(state[side + "_arm"][:5], dtype=float)
        if self.hold is None:
            seed_manual(self.path, ta_profile(task, self.alignment))
            read_manual(self.path, side)
            sides = ("left_arm", "right_arm") if task == "sort" else ("right_arm",)
            self.hold = np.concatenate([state[s] for s in sides]).astype(float)
        else:
            if self.panel is None:
                self.panel = Panel(q, side=side, profile=self.path)
                self.cleanup = finalize(self, self.panel.close)
            self.hold[:5] = self.panel.step(q)
        return self.hold.copy()
