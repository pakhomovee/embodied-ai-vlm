"""Right-arm red-on-green Stack with continuous physics-time scoring."""
from math import ceil

import numpy as np

from so101.config import compose_run
from .cube_env import CubeEnv, pose_list
from .pickup import PickupTracker


class StackEnv(CubeEnv):
    roles = ("red", "green")
    task = "stack"
    # Keep the historical 5 mm metric for rollout diagnostics only.
    diagnostic_center_tolerance_m = 0.005

    def __init__(self, config=None):
        config = compose_run("stack_env") if config is None else config
        super().__init__(config, ("right",), "stack the red cube on the green cube")
        self.required_ticks = ceil(config.dwell_s * self.station.scene.physics_hz)
        if self.required_ticks < 1 or min(config.clearance_m,
                                          config.stable_linear_m_s, config.stable_angular_rad_s) < 0:
            raise ValueError("Invalid Stack placement or stability thresholds")

    def close(self):
        self.arm_links = set()
        super().close()

    def spawn(self, seed):
        self.had_grasp = False
        self.stable_ticks = 0
        self.arm_links = set(self.world.right.links + self.world.left.links)
        manifest = super().spawn(seed)
        self.pickup = PickupTracker(self.station.scene.physics_hz, self.measure()[0])
        return manifest

    def _evaluate(self, advance):
        red, green = self.cubes["red"], self.cubes["green"]
        red_contacts = list(self.contacts(red))
        green_contacts = list(self.contacts(green))
        jaws, grasped = self.grasp(red_contacts)
        released = self.released(red_contacts + green_contacts)
        red_supported = self.supports(red_contacts, green.body, green)
        green_supported = self.supports(green_contacts, self.table_body)
        delta = red.pose.p - green.pose.p
        offset = float(np.linalg.norm(delta[:2]))
        linear = {r: float(np.linalg.norm(c.body.linear_velocity)) for r, c in self.cubes.items()}
        angular = {r: float(np.linalg.norm(c.body.angular_velocity)) for r, c in self.cubes.items()}
        stable = (max(linear.values()) <= self.config.stable_linear_m_s and
                  max(angular.values()) <= self.config.stable_angular_rad_s)
        if advance:
            self.had_grasp |= grasped
            qualifies = (self.had_grasp and released and red_supported and green_supported and
                         delta[2] > 0 and stable)
            self.stable_ticks = self.stable_ticks + 1 if qualifies else 0
        bottoms = {r: float(c.bounds()[0][2]) for r, c in self.cubes.items()}
        reason = None
        if min(bottoms.values()) < -self.station.layout.table_thickness_m:
            reason = "fall"
        elif self.stable_ticks >= self.required_ticks:
            reason = "success"
        return {"object_poses": {r: pose_list(c.body.entity.pose) for r, c in self.cubes.items()},
                "object_centers_m": {r: c.pose.p.tolist() for r, c in self.cubes.items()},
                "contact_jaws": jaws, "grasped": grasped, "had_red_grasp": self.had_grasp,
                "released": released, "red_supported_by_green": red_supported,
                "green_supported_by_table": green_supported, "center_offset_m": offset,
                "centered": offset <= self.diagnostic_center_tolerance_m,
                "stable": stable, "linear_m_s": linear,
                "angular_rad_s": angular, "stable_ticks": self.stable_ticks,
                "required_ticks": self.required_ticks, "bottom_heights_m": bottoms}, reason

    def measure(self):
        return self._evaluate(False)

    def measure_tick(self):
        info, reason = self._evaluate(True)
        self.pickup.observe(info, self.physics_ticks)
        info["first_pickup_tick"] = self.pickup.first_pickup_tick
        info["grasp_start_tick"] = self.pickup.grasp_start_tick
        return info, reason
