"""Offline-only perturbations for the home Tower evaluation. Never imported by the console."""
from collections import Counter

import cv2 as cv
import numpy as np
import sapien

from so101.policy.scripted.home_follower import station_policy
from so101.policy.scripted.home_vision import CUBE


def photo_layout(path):
    """Use eight measured supply poses, retaining simulated reference and subsequent feedback."""
    image = cv.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read overhead frame {path}")
    if image.shape[:2] not in ((720, 1280), (480, 640)):
        raise ValueError("Expected a full phone frame or console resize")
    policy = station_policy()
    view = policy.phone.registered_view(cv.resize(image, (640, 480))[:, :, ::-1])
    if view is None:
        raise ValueError("Cannot register overhead frame")
    cubes = policy.phone.loose(view)
    if Counter(c.colour for c in cubes) != Counter(red=2, yellow=2, blue=2, green=2):
        raise ValueError(f"Need two loose cubes per colour. Diagnostics: {policy.log}")
    if any(np.linalg.norm(c.xy - other.xy) < np.sqrt(2) * CUBE
           for i, c in enumerate(cubes) for other in cubes[:i]):
        raise ValueError("Overlapping supply bounds in overhead frame")
    return cubes


class ContactStress:
    """Controlled interventions at an open grasp and after the fingers clear the cube."""

    def __init__(self, seed, mode, photo=None):
        self.mode = mode
        self.supply = photo_layout(photo) if photo else None
        self.events = []
        self.rng = np.random.default_rng([seed, 929])
        self.friction = {}
        for key in ("wood_contact", "jaw_contact", "table_contact"):
            scale = self.rng.uniform(.8, 1.2)
            self.friction[key] = scale if mode in ("all", "friction") else 1.

    def configure(self, plant):
        for key, scale in self.friction.items():
            static, dynamic, bounce = plant[key]
            plant[key] = [static * scale, dynamic * scale, bounce]

    def arrange(self, task):
        if self.supply is None:
            return
        pool = self.supply.copy()
        for colour, cube in zip(task.colours[:8], task.sim.cubes[:8]):
            c = next(c for c in pool if c.colour == colour)
            pool.remove(c)
            cube.pose = sapien.Pose([*c.xy, CUBE / 2 + .00002],
                                    [np.cos(c.yaw / 2), 0, 0, np.sin(c.yaw / 2)])
        task.sim.step(ticks=task.sim.hz)

    def attach(self, policy, task):
        def perturb(label):
            if label == "before grasp":
                # Displace the supply along the pads while the jaws are open.
                # The policy still sees only camera and encoder observations.
                at = policy.centre()
                self.cube = min(task.sim.cubes[:8], key=lambda c: np.linalg.norm(c.pose.p - at))
                if np.linalg.norm(self.cube.pose.p - at) > .025:
                    raise RuntimeError("No nearby cube for stress fixture")
                shift = self.rng.uniform(-.003, .003)
                angle = self.rng.uniform(-12., 12.)
                if self.mode not in ("all", "grasp"):
                    shift = 0.
                if self.mode not in ("all", "rotation"):
                    angle = 0.
                self.events.append(dict(step=task.steps, shift_mm=shift * 1000, yaw_deg=angle, freed=False))
                if shift:
                    delta = shift * np.array([-np.sin(policy.yaw), np.cos(policy.yaw), 0])
                    pose = self.cube.pose
                    self.cube.pose = sapien.Pose(pose.p + delta, pose.q)
            elif label == "freed":
                event = self.events[-1]
                event["freed"] = True
                # A yaw perturbation about the block center, not a model of opening forces.
                if event["yaw_deg"]:
                    half = np.radians(event["yaw_deg"]) / 2
                    pose = self.cube.pose
                    rotation = sapien.Pose(q=[np.cos(half), 0, 0, np.sin(half)])
                    self.cube.pose = sapien.Pose(pose.p, (rotation * pose).q)
        policy.trace = perturb

    def summary(self):
        return dict(mode=self.mode, friction=self.friction, events=self.events,
                    supply=None if self.supply is None else [
                        [c.colour, *c.xy.tolist(), c.yaw, c.overlap] for c in self.supply])
