"""MT-01 with the measured home wrist adapter, for Track 1's PolicyFileAdapter."""

import hashlib
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from scripts.check_mt01_stack_inputs import load_model
from scripts.finetune_mt01_wrist import adapted
from scripts.mt01_wrist_rollout import MODEL, decoder, history, resized

WRIST = Path(__file__).resolve().parents[1] / "output/mt01-wrist/home-corrected.safetensors"
WRIST_DIGEST = "f20dbd197d3021116ece1be419997e5c9675b63074061b62440408014bb3184d"
PROMPTS = {"lift the cube": "lift", "stack the red cube on the green cube": "stack"}


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"


class DummyPolicy:
    def enable_normalized(self):
        # V2 Lift does not supply the calibration spans to the submission.
        raise ValueError("MT-01 requires degrees. Pass --no-normalized or uncheck Normalized.")

    def __init__(self, config):
        if config.policy_type != "single_arm":
            raise ValueError("The home wrist adapter supports single-arm Lift and Stack only.")
        if hashlib.sha256(WRIST.read_bytes()).hexdigest() != WRIST_DIGEST:
            raise ValueError("Unexpected home wrist weights")
        cv.setNumThreads(2)
        torch.set_num_threads(3)
        self.model = adapted(load_model(MODEL), WRIST)
        self.grip = decoder(MODEL)()
        cfg = json.loads((MODEL / "config.json").read_text())
        self.tasks = cfg["tasks"]
        self.stride = cfg["stride"]
        self.bounds = [np.array(cfg["targets"][name]) for name in ("lower", "upper", "slew")]
        self.reset()

    def reset(self):
        self.images = deque(maxlen=4)
        self.states = deque(maxlen=4)
        self.step = 0
        self.previous = self.chunk = self.task = None
        self.close = False

    def _plan(self, task, q, frames):
        self.images.append(np.stack([resized(frame) for frame in frames]))
        self.states.append(np.array([*q, self.close], dtype=np.float32))
        prediction = self.model(
            torch.from_numpy(history(self.images)[None]),
            torch.from_numpy(history(self.states)[None, :, None, :]),
            torch.tensor([self.tasks.index(task)]),
        )[0]
        if prediction.shape != (1, 30, 1, 6) or not torch.isfinite(prediction).all():
            raise ValueError("Invalid MT-01 prediction")
        return prediction[0, : self.stride, 0].numpy()

    def close_request(self, requested, previous):
        return requested

    @torch.inference_mode()
    def get_action(self, observation):
        """Return one absolute target so the jaw decoder gets fresh feedback every tick."""
        task = PROMPTS.get(observation["prompt"])
        if task is None or self.task not in (None, task):
            raise ValueError("Unknown task or missing reset between tasks")
        q = np.asarray(observation["state"]["right_arm"], dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all() or not 0 <= q[5] <= 100:
            raise ValueError("Expected five finite angles and gripper opening in percent")
        frames = [observation["images"][name] for name in ("front", "wrist")]
        if any(f.dtype != np.uint8 or f.shape != (480, 640, 3) for f in frames):
            raise ValueError("Expected two 640 by 480 uint8 RGB frames")

        index = self.step % self.stride
        if index == 0:
            self.task = task
            self.chunk = self._plan(task, q, frames)

        prev = q if self.previous is None else self.previous
        proposal = self.chunk[index].astype(float)
        self.close = self.close_request(bool(proposal[5] > 0), prev[5])
        proposal[5] = self.grip.target(prev[5], q[5], close=self.close, step=self.step)
        lo, hi, slew = self.bounds
        target = np.clip(np.clip(proposal, prev - slew, prev + slew), lo, hi)
        if np.any(np.abs(target - prev) > slew + 1e-5):
            raise ValueError("Initial pose too far outside checkpoint limits")
        self.previous = target.astype(np.float32)
        self.step += 1
        return self.previous.copy()
