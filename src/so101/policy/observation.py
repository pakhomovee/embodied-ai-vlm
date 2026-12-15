"""Load identical frame and joint history in training and in the console."""
from collections import deque

import cv2
import numpy as np

from so101.actuator.targets import vector

VIEWS = ("front", "wrist")
PROMPTS = {"lift": "lift the cube", "stack": "stack the red cube on the green cube"}


def resize_views(images, size, roles=VIEWS):
    views = []
    for role in roles:
        rgb = images[role]
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"{role} requires 480 × 640 RGB uint8")
        views.append(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).transpose(2, 0, 1))
    return np.stack(views)


def stack_input(previous, current, previous_target, targets):
    old_images, old_state = previous
    images, state = current

    def normalize(value):
        return np.concatenate([targets.norm(row) for row in np.asarray(value).reshape(-1, 6)])

    return {
        "rgb": np.stack((old_images, images)),
        "joints": np.stack([normalize(value) for value in (old_state, state, previous_target)]),
    }


class ObservationHistory:
    def __init__(self, targets, size, stride=1, *, arms=("right",)):
        self.arms = arms
        self.views = VIEWS if len(arms) == 1 else ("front", "left_wrist", "right_wrist")
        self.targets = targets
        self.size = size
        self.stride = stride
        self.reset()

    def reset(self):
        self.previous = deque(maxlen=self.stride)
        self.previous_target = None

    def encode(self, observation):
        state = np.concatenate([vector(observation["state"][s + "_arm"]) for s in self.arms])
        current = (resize_views(observation["images"], self.size, self.views), state)
        if not self.previous:
            self.previous_target = state
        encoded = stack_input(self.previous[0] if self.previous else current, current, self.previous_target, self.targets)
        self.previous.append(current)
        return encoded

    def command(self, proposal):
        pairs = zip(np.asarray(proposal).reshape(-1, 6), self.previous_target.reshape(-1, 6), strict=True)
        self.previous_target = np.concatenate([self.targets.command(a, prev) for a, prev in pairs])
        return self.previous_target.copy()
