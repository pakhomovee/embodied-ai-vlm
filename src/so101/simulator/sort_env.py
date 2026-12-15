"""Two-follower Sort with simultaneous scoring of both physical placements."""

from math import ceil

import numpy as np

from so101.config import compose_run

from .cube_env import CubeEnv, pose_list


class SortEnv(CubeEnv):
    task = "sort"
    roles = ("red", "green")
    start_zone = "middle"

    def __init__(self, config=None):
        config = compose_run("sort_env") if config is None else config
        super().__init__(config, ("left", "right"), "sort the cubes by color")
        self.destinations = dict(config.destinations)
        if set(self.destinations) != set(self.roles) or set(
            self.destinations.values()
        ) != {"left", "right"}:
            raise ValueError("Assign red and green to distinct outer zones")
        self.required_ticks = ceil(config.dwell_s * self.station.scene.physics_hz)
        if (
            self.required_ticks < 1
            or config.carry_distance_m <= 0
            or min(
                config.clearance_m,
                config.stable_linear_m_s,
                config.stable_angular_rad_s,
            )
            < 0
        ):
            raise ValueError("Invalid Sort transport or stability thresholds")
        self.zones = self.station.layout.zones

    def close(self):
        self.arm_links = set()
        super().close()

    def spawn(self, seed):
        self.stable_ticks = 0
        self.pickups = {}
        self.carried = {side: set() for side in self.arms}
        self.arm_links = set(self.world.left.links + self.world.right.links)
        manifest = super().spawn(seed)
        return {
            **manifest,
            "start_zone": self.start_zone,
            "destinations": self.destinations.copy(),
        }

    def _track_carry(self, side, role, grasped, xy):
        """Track transport for arm coordination and diagnostics only."""
        key = side, role
        if not grasped:
            self.pickups.pop(key, None)
            return
        if key not in self.pickups:
            low, high = self.zones[self.start_zone]
            if np.all(xy >= low) and np.all(xy <= high):
                self.pickups[key] = xy.copy()
        elif np.linalg.norm(xy - self.pickups[key]) >= self.config.carry_distance_m:
            self.carried[side].add(role)

    def in_destination(self, role, low, high):
        zone_low, zone_high = self.zones[self.destinations[role]]
        return bool(np.all(low[:2] >= zone_low) and np.all(high[:2] <= zone_high))

    def placement(self, role, contacts):
        """Current physical placement shared with the expert, without advancing dwell."""
        cube = self.cubes[role]
        low, high = cube.bounds()
        inside = self.in_destination(role, low, high)
        released = self.released(contacts)
        linear = float(np.linalg.norm(cube.body.linear_velocity))
        angular = float(np.linalg.norm(cube.body.angular_velocity))
        stable = (
            linear <= self.config.stable_linear_m_s
            and angular <= self.config.stable_angular_rad_s
        )
        supported = self.supports(contacts, self.table_body)
        return {
            "destination": self.destinations[role],
            "inside": inside,
            "released": released,
            "supported": supported,
            "stable": stable,
            "linear_m_s": linear,
            "angular_rad_s": angular,
            "bottom_height_m": float(low[2]),
            "placed": inside and released and supported and stable,
        }

    def _evaluate(self, advance):
        objects = {}
        for role, cube in self.cubes.items():
            contacts = list(self.contacts(cube))
            objects[role] = self.placement(role, contacts)
            held_by = []
            for side in self.arms:
                _, held = self.grasp(contacts, side)
                if held:
                    held_by.append(side)
                if advance:
                    self._track_carry(side, role, held, cube.pose.p[:2])
            objects[role]["held_by"] = held_by

        both_carried = any(
            left != right
            for left in self.carried["left"]
            for right in self.carried["right"]
        )
        if advance:
            qualifies = all(item["placed"] for item in objects.values())
            self.stable_ticks = self.stable_ticks + 1 if qualifies else 0
        reason = None
        if any(
            item["bottom_height_m"] < -self.station.layout.table_thickness_m
            for item in objects.values()
        ):
            reason = "fall"
        elif self.stable_ticks >= self.required_ticks:
            reason = "success"
        return {
            "object_poses": {
                r: pose_list(c.body.entity.pose) for r, c in self.cubes.items()
            },
            "objects": objects,
            "carried": {s: sorted(roles) for s, roles in self.carried.items()},
            "both_carried": both_carried,
            "stable_ticks": self.stable_ticks,
            "required_ticks": self.required_ticks,
        }, reason

    def measure(self):
        return self._evaluate(False)

    def measure_tick(self):
        return self._evaluate(True)
