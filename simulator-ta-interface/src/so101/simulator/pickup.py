"""Track acquisition of a red cube from contact and underside clearance."""

from math import ceil, dist


PICKUP_HEIGHT_M = 0.02
PICKUP_DWELL_S = 0.5
PICKUP_DEADLINE_STEPS = 300


class PickupTracker:
    def __init__(self, ticks_per_second, initial):
        self.required_ticks = ceil(PICKUP_DWELL_S * ticks_per_second)
        self.streak = 0
        self.first_contact_tick = None
        self.first_grasp_tick = None
        self.first_pickup_tick = None
        self.grasp_start_tick = None
        self.peak_red_height_m = self.height(initial)
        centers = initial.get("object_centers_m", {})
        self.green_start = centers["green"][:2] if "green" in centers else None
        self.green_displacement_m = 0.0

    @staticmethod
    def height(info):
        if "bottom_heights_m" in info:
            return info["bottom_heights_m"]["red"]
        return info["bottom_height_m"]

    def observe(self, info, tick):
        height = self.height(info)
        self.peak_red_height_m = max(self.peak_red_height_m, height)
        if self.first_contact_tick is None and info["contact_jaws"]:
            self.first_contact_tick = tick
        if self.first_grasp_tick is None and info["grasped"]:
            self.first_grasp_tick = tick
        if self.first_pickup_tick is None:
            if not info["grasped"]:
                self.grasp_start_tick = None
            elif self.grasp_start_tick is None:
                self.grasp_start_tick = tick
            if self.green_start is not None:
                green = info["object_centers_m"]["green"][:2]
                self.green_displacement_m = max(self.green_displacement_m, dist(self.green_start, green))
            self.streak = self.streak + 1 if info["grasped"] and height >= PICKUP_HEIGHT_M else 0
            if self.streak >= self.required_ticks:
                self.first_pickup_tick = tick
