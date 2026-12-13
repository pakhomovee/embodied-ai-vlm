"""Load identical frame and joint history in training and in the console."""
from collections import deque
import cv2
import numpy as np

from so101.actuator.targets import vector


VIEWS = ("front", "wrist")
PROMPTS = {"lift": "lift the cube", "stack": "stack the red cube on the green cube"}


def resize_views(images, size):
    # Match the contiguous CHW layout sent by simulator workers, even in
    # serial inference where there is no serialization to enforce it.
    width, height = size
    views = np.empty((len(VIEWS), 3, height, width), dtype=np.uint8)
    for index, role in enumerate(VIEWS):
        rgb = images[role]
        if rgb.shape != (480, 640, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"{role} requires 480 × 640 RGB uint8")
        views[index] = cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).transpose(2, 0, 1)
    return views


def stack_input(previous, current, previous_target, targets):
    old_images, old_state = previous
    images, state = current
    return {
        "rgb": np.stack((old_images, images)),
        "joints": np.stack([targets.norm(value) for value in (old_state, state, previous_target)]),
    }


class ObservationHistory:
    def __init__(self, targets, size, stride=1):
        self.targets = targets
        self.size = size
        self.stride = stride
        self.reset()

    def reset(self):
        self.previous = deque(maxlen=self.stride)
        self.previous_target = None

    def encode(self, observation):
        return self.encode_frame(resize_views(observation["images"], self.size), observation["state"]["right_arm"])

    def encode_frame(self, rgb, right_arm):
        state = vector(right_arm)
        current = (rgb, state)
        if not self.previous:
            self.previous_target = state
        encoded = stack_input(self.previous[0] if self.previous else current, current, self.previous_target, self.targets)
        self.previous.append(current)
        return encoded

    def command(self, proposal):
        self.previous_target = self.targets.command(proposal, self.previous_target)
        return self.previous_target.copy()
