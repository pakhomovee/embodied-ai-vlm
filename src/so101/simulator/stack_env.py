"""Right-arm red-on-green Stack with continuous physics-time scoring."""
from math import ceil

import numpy as np

from so101.config import compose_run
from .cube_env import CubeEnv, pose_list


class StackEnv(CubeEnv):
    roles = ("red", "green")
    task = "stack"

    def __init__(self, config=None):
        config = compose_run("stack_env") if config is None else config
        super().__init__(config, ("right",), "stack the red cube on the green cube")
        self.required_ticks = ceil(config.dwell_s * self.station.scene.physics_hz)
        if self.required_ticks < 1 or min(config.clearance_m, config.center_tolerance_m,
                                          config.stable_linear_m_s, config.stable_angular_rad_s) < 0:
            raise ValueError("Invalid Stack placement or stability thresholds")

    def close(self):
        self.arm_links = set()
        super().close()

    def spawn(self, seed):
        self.had_grasp = False
        self.stable_ticks = 0
        self.arm_links = set(self.world.right.links + self.world.left.links)
        return super().spawn(seed)

    def _evaluate(self, advance):
        red, green = self.cubes["red"], self.cubes["green"]
        red_contacts = list(self.contacts(red))
        green_contacts = list(self.contacts(green))
        jaws, grasped = self.grasp(red_contacts)
        released = not any(other in self.arm_links and any(p.separation <= 1e-5 for p in points)
                           for other, points, _ in red_contacts + green_contacts)
        red_supported = self.supports(red_contacts, green.body, green)
        green_supported = self.supports(green_contacts, self.table_body)
        delta = red.pose.p - green.pose.p
        offset = float(np.linalg.norm(delta[:2]))
        linear = {r: float(np.linalg.norm(c.body.linear_velocity)) for r, c in self.cubes.items()}
        angular = {r: float(np.linalg.norm(c.body.angular_velocity)) for r, c in self.cubes.items()}
        stable = (max(linear.values()) <= self.config.stable_linear_m_s and
                  max(angular.values()) <= self.config.stable_angular_rad_s)
        centered = offset <= self.config.center_tolerance_m
        if advance:
            self.had_grasp |= grasped
            qualifies = (self.had_grasp and released and red_supported and green_supported and
                         delta[2] > 0 and centered and stable)
            self.stable_ticks = self.stable_ticks + 1 if qualifies else 0
        bottoms = {r: float(c.bounds()[0][2]) for r, c in self.cubes.items()}
        reason = None
        if min(bottoms.values()) < -self.station.layout.table_thickness_m:
            reason = "fall"
        elif self.stable_ticks >= self.required_ticks:
            reason = "success"
        return {"object_poses": {r: pose_list(c.body.entity.pose) for r, c in self.cubes.items()},
                "contact_jaws": jaws, "grasped": grasped, "had_red_grasp": self.had_grasp,
                "released": released, "red_supported_by_green": red_supported,
                "green_supported_by_table": green_supported, "center_offset_m": offset,
                "centered": centered, "stable": stable, "linear_m_s": linear,
                "angular_rad_s": angular, "stable_ticks": self.stable_ticks,
                "required_ticks": self.required_ticks, "bottom_heights_m": bottoms}, reason

    def measure(self):
        return self._evaluate(False)

    def measure_tick(self):
        return self._evaluate(True)
