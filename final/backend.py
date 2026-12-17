"""Device contract. Positions in radians, poses in table metres."""

from pathlib import Path
import json
from math import ceil
import numpy as np

ROOT = Path(__file__).resolve().parent
BIAS = np.array([3.0, -2.0, -3.0, 1.0, 5.0])


class Backend:
    def __init__(self, task, mode, profile):
        self.geometry = json.loads((ROOT / "geometry.json").read_text())[task]
        settings = json.loads(
            (ROOT / "calibration" / "profiles" / mode / (profile + ".json")).read_text()
        )
        self.sides = ("left", "right") if task == "sort" else ("right",)
        self.bias, self.base = {}, {}
        for side in self.sides:
            offset = np.array(settings[side + "_arm"][:5], float)
            delta = np.array(settings["root_delta_world_mm"][side], float)
            if (
                offset.shape != (5,)
                or delta.shape != (3,)
                or not np.all(abs(offset) <= 25)
                or not np.all(abs(delta) <= 50)
            ):
                raise ValueError("Invalid calibration for " + side)
            self.bias[side] = offset
            self.base[side] = delta / 1000

    def read(self, side):
        raise NotImplementedError

    def view(self, side):
        raise NotImplementedError

    def step(self, side, q=None, jaw=None):
        raise NotImplementedError

    def hold(self, side, seconds):
        for _ in range(ceil(self.hz * seconds)):
            self.step(side)
