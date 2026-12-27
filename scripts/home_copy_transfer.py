"""Reproducible evaluation fixtures for the home console. No changes to the task score."""
import cv2 as cv
import numpy as np

from so101.policy.scripted.home_follower import station_calibration
from so101.simulator.home_copy import PILOT
from so101.simulator.home_copy_task import HomeCopyTask


class ConsoleViews(dict):
    """Keep lazy rendering. Both controllers receive the same full-frame console resize."""

    def __init__(self, sample, jaw_bias, gain):
        state = sample["state"].copy()
        state[:5] = np.round(state[:5] * 4095 / 360) * 360 / 4095
        state[5] = np.round((state[5] + jaw_bias) * 10) / 10
        super().__init__(state=state, t=sample["t"])
        self.sample, self.gain = sample, gain

    def __missing__(self, key):
        if key not in ("phone", "wrist"):
            raise KeyError(key)
        rgb = self.sample[key]
        if key + "_t" in self.sample:
            self[key + "_t"] = self.sample[key + "_t"]
        if rgb is not None:
            if key == "phone":
                rgb = cv.resize(cv.resize(rgb, (640, 480)), (1280, 720))
            if self.gain is not None:
                rgb = cv.convertScaleAbs(rgb, alpha=self.gain)
        self[key] = rgb
        return rgb


def station_episode(seed, levels, condition, *, visuals, timed_cameras, hz, stress=None):
    """Plant and policy have the same saved alignment, before any test perturbation."""
    kin, layout = station_calibration()
    saved = dict(PILOT, phone_K=layout["phone_K"], marks_uv=layout["mark_centers_uv"])
    plant = dict(saved)
    jaw_bias, gain = 0., None
    if condition == "transfer":
        rng = np.random.default_rng([seed, 273])
        shift = rng.uniform(-6, 6, 2)
        plant["marks_uv"] = (np.array(saved["marks_uv"]) + shift).tolist()
        extra = rng.uniform(2, 6)
        plant["servo"] = dict(saved["servo"], delay_ticks=(np.array(saved["servo"]["delay_ticks"]) + extra).tolist())
        jaw_bias = rng.uniform(-1.5, 1.5)
        gain = rng.uniform(.80, 1.1)
    if stress is not None:
        stress.configure(plant)
    task = HomeCopyTask(seed, levels, arm="pilot", visuals=visuals, timed_cameras=timed_cameras,
                        station_config=plant, root_pose=kin.root_pose, control_hz=hz)
    if stress is not None:
        stress.arrange(task)
    return task, kin, saved, lambda obs: ConsoleViews(obs, jaw_bias, gain)
