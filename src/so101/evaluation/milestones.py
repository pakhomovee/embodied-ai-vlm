"""Read-only physics-tick summaries for the multitask evaluator."""

from collections import Counter

from so101.simulator.pickup import PICKUP_HEIGHT_M


class Milestones:
    def __init__(self, task):
        self.task = task
        self.first = {}
        self.peak_ticks = 0
        self.interruptions = Counter()

    def __call__(self, info, tick):
        first = self.first
        if self.task == "sort":
            for role, obj in info["objects"].items():
                if obj["held_by"]:
                    first.setdefault(role + "_grasp", tick)
                    if obj["bottom_height_m"] >= PICKUP_HEIGHT_M:
                        first.setdefault(role + "_raised", tick)
                if obj["inside"]:
                    first.setdefault(role + "_inside", tick)
                if obj["placed"]:
                    first.setdefault(role + "_placed", tick)
        else:
            if info["contact_jaws"]:
                first.setdefault("contact", tick)
            if info["grasped"]:
                first.setdefault("grasp", tick)
            if self.task == "lift":
                self.interruptions.update(info["hold_interruptions"])
                return
            if info["grasped"] and info["bottom_heights_m"]["red"] >= PICKUP_HEIGHT_M:
                first.setdefault("raised", tick)
            if info["had_red_grasp"] and info["red_supported_by_green"] and (
                info["object_centers_m"]["red"][2] > info["object_centers_m"]["green"][2]
            ):
                first.setdefault("supported", tick)
                if info["released"]:
                    first.setdefault("released_on_green", tick)
        self.peak_ticks = max(self.peak_ticks, info["stable_ticks"])

    def summary(self, env, info):
        result = dict(first_tick=self.first, physics_hz=env.station.scene.physics_hz,
                      required_ticks=info["required_ticks"])
        if self.task == "lift":
            result.update(longest_hold_ticks=info["longest_hold_ticks"],
                          first_crossing_tick=info["first_crossing_tick"],
                          interruptions=dict(self.interruptions))
        else:
            result["longest_dwell_ticks"] = self.peak_ticks
            if self.task == "stack":
                result.update(first_pickup_tick=info["first_pickup_tick"],
                              final_grasp=info["grasped"], final_released=info["released"])
            else:
                result.update(carried=info["carried"], final=info["objects"])
        return result
