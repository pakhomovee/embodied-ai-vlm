"""Course console entry point for the camera-based scripted policy (Lift, Stack and Sort).

Deployable: each step it sees only what the console provides (RGB frames, joint state
and the prompt) plus the station's documented calibration in ``configs/``. It finds
the cubes in the front camera, plans top-down or tilted grasps with the follower's URDF
kinematics, and issues joint targets through the shared action adapter.

    .venv/bin/python scripts/robot_console.py /path/to/embodied-ai-vlm/scripts/scripted_eval.py

Before a physical trial, check that the real front camera's mount pose matches
``configs/setup/ta_fixed.yaml`` (the default, see ``SETUP``) and that the colour thresholds in
``so101/policy/scripted/perception.py`` find the real cubes (see the wiki page
``wiki/policy/scripted-expert.md``).
"""
import os
from dataclasses import dataclass

from so101.config import compose_run
from so101.policy.scripted.expert import EXPERTS
from so101.policy.scripted.world import CameraWorld

# Environment preset (station geometry, zones and destinations) and cube roles per task.
TASKS = {"lift": ("lift_hold_env", ("red",)),
         "stack": ("stack_env", ("red", "green")),
         "sort": ("sort_env", ("red", "green"))}


# Station calibration the policy plans with. ``ta_fixed`` is the profile fitted to the TA
# recordings of the real station (joint zeros, arm bases, jaw range, front-camera pose), so it
# is the default for the robot. Set SO101_SETUP=track1 for the original nominal station.
SETUP = os.environ.get("SO101_SETUP", "ta_fixed")


def task_from_prompt(prompt):
    text = prompt.lower()
    for task in ("sort", "stack", "lift"):
        if task in text:
            return task
    raise ValueError(f"Unrecognized task prompt: {prompt!r}")


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


class DummyPolicy:
    def __init__(self, config):
        self.mode = config.policy_type
        self.expert = None
        self.task = None

    def reset(self):
        self.expert = None

    def get_action(self, observation):
        task = task_from_prompt(observation["prompt"])
        if (task == "sort") != (self.mode == "dual_arm"):
            raise ValueError(f"{task} does not match the console's {self.mode} mode")
        if self.expert is None or task != self.task:
            preset, roles = TASKS[task]
            self.task = task
            self.expert = EXPERTS[task]()
            self.expert.reset(CameraWorld(compose_run(preset, [f"setup={SETUP}"]), roles=roles))
        return self.expert.act(observation)
