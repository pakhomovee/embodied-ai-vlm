"""Luca's RGB-only scripted expert using the registered TA station."""
from dataclasses import dataclass
from so101.config import compose_run
from so101.policy.scripted.expert import EXPERTS
from so101.policy.scripted.world import CameraWorld
import numpy as np
from console.mt06_b import calibrate as calibration
from console.team.common import DegreePolicy, ta_profile, task_for


TASKS = {
    "lift": ("lift_hold_env", ("red",)),
    "stack": ("stack_env", ("red", "green")),
    "sort": ("sort_env", ("red", "green")),
}


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


class RegisteredCamera:
    def __init__(self, pose):
        self.pose = pose

    def to_plane(self, pixels, height):
        return calibration.intersect(calibration.rays(pixels), self.pose, height * 1000) / 1000

    def to_pixel(self, points):
        return calibration.project(np.asarray(points).reshape(-1, 3) * 1000, self.pose)


class DummyPolicy(DegreePolicy):
    def __init__(self, config):
        self.alignment_path = getattr(config, "alignment", None)
        self.mode = config.policy_type
        self.reset()

    def reset(self):
        self.expert = None

    def get_action(self, observation):
        task = task_for(observation["prompt"], self.mode)
        if self.expert is None or self.task != task:
            profile = ta_profile(task, self.alignment_path)
            preset, roles = TASKS[task]
            cfg = compose_run(preset, ["setup=ta_fixed"])
            for side, model in profile.wrists.items():
                cfg.setup.arm.ta[side].joint_delta_deg = model["joint_delta_deg"]
                cfg.setup.arm.ta[side].root_delta_world_mm = model["root_delta_world_mm"]
            self.task = task
            self.expert = EXPERTS[task]()
            world = CameraWorld(cfg, roles=roles)
            world.camera = RegisteredCamera(profile.front_pose)
            world.observe(observation)
            for role in roles:
                world.cube(role)
            self.expert.reset(world)
        return self.expert.act(observation)
