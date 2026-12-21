"""MT-06 ensemble for the single-arm Track 1 console. No device I/O."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

from scripts.mt01_course_policy import DummyPolicy as SingleArmPolicy
from scripts.mt01_course_policy import DummyPolicyConfig as DummyPolicyConfig
from scripts.mt01_wrist_rollout import resized

REPO = "StanleyYang/so101-multitask-dagger-mt06-ensemble"
REVISION = "42c43b2590d47436a0a11063f2b0e8bc3e0efc51"
FILES = {
    "config.json": "76f27967898b9dceda28b7df5f95afa89273ec15f481545b157ec12ab93c9777",
    "model.safetensors": "4a863e551820d28eeb114acde9e7636322fc231f81963fc3be80fe96661f9d31",
    "modeling_so101.py": "fbebf4eb333af9ae10e985573a0c148b198aaf4c577883fc945a250aacd0aa5e",
    "gripper.py": "4941364c7c9bcec856bd5ee4450bc98ac456fd71a0dd8acab98da736bf0cabc9",
}
ROUND = os.environ.get("MT06_ROUND", "76")
if ROUND == "30":
    REVISION = "dcf21e070aa03b43744bb92b6204ea087ad6f6b2"
    FILES.update({
        "config.json": "34940a43fd426ee40fb516ff5668586535d9480e84f550bbb9156af00ce16d5d",
        "model.safetensors": "893ea8aee95062c2a87962fcbdda5511982b092c8fe646ec94d09c5aac63b04f",
    })
elif ROUND == "76":
    from console.mt06_b.dummy_eval import DIGESTS, MODEL_REPO, RELEASE_REVISION

    REPO, REVISION, FILES = MODEL_REPO, RELEASE_REVISION, DIGESTS
elif ROUND != "20":
    raise ValueError("MT06_ROUND must be 20, 30 or 76")
MODEL = Path(__file__).resolve().parents[1] / "runs" / "mt06" / REVISION[:8]
# First published Lift evaluation seed. Recreate the same stream on Check and Run.
EPISODE_SEED = 9_000_000


class FinishClose:
    """Complete one normal 46 to 17 percent target ramp, never wait for contact."""

    def __init__(self):
        self.remaining = 0

    def __call__(self, requested, previous, grip):
        if not self.remaining and requested and grip.building_pressure(previous):
            self.remaining = 8
        if not self.remaining:
            return requested
        self.remaining -= 1
        # The next decoder call seats the jaws at 17 from (24.05, 27].
        if previous <= grip.closed_pct + 10:
            self.remaining = 0
        return True


def verify_release():
    for name, digest in FILES.items():
        path = MODEL / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Missing or unexpected MT-06 file {path}. See experiments/mt06-home.md")


def _module(name):
    spec = importlib.util.spec_from_file_location(f"mt06_{name}", MODEL / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class DummyPolicy(SingleArmPolicy):
    """Share the TA per-command decoder loop. The release owns all history and switching."""

    def __init__(self, config, *, episode_seed=EPISODE_SEED):
        if config.policy_type != "single_arm":
            raise ValueError("This MT-06 home launcher supports single-arm Lift and Stack.")
        verify_release()
        cv.setNumThreads(2)
        torch.set_num_threads(3)
        cfg = json.loads((MODEL / "config.json").read_text())
        self.tasks = cfg["tasks"]
        self.stride = cfg["stride"]
        self.bounds = [np.array(cfg["targets"][name]) for name in ("lower", "upper", "slew")]
        self.model = _module("modeling_so101").load_policy(MODEL, device="cpu")
        self.grip = _module("gripper").BinaryGripper()
        self.episode_seed = episode_seed
        self.finish_close = False
        self.grasp_lift = None
        self.on_plan = None
        self.reset()

    def enable_normalized(self):
        raise ValueError("MT-06 expects measured joint angles in degrees. Uncheck Normalized.")

    def reset(self):
        if self.grasp_lift is not None:
            self.grasp_lift.reset()
        self.close_ramp = FinishClose()
        self.step = 0
        self.previous = self.chunk = self.task = None
        self.close = False
        self.model.start_episode(0, seed=self.episode_seed)

    def close_request(self, requested, previous):
        if self.grasp_lift is not None and self.task == "lift":
            return self.grasp_lift.phase != "approach" or requested
        if self.finish_close and self.task == "lift":
            return self.close_ramp(requested, previous, self.grip)
        return requested

    def get_action(self, observation):
        if self.grasp_lift is None:
            return super().get_action(observation)
        if self.finish_close or observation["prompt"] != "lift the cube":
            raise ValueError("Grasp and lift requires Lift with the standard decoder.")
        q = np.asarray(observation["state"]["right_arm"], dtype=float)
        previous = q if self.previous is None else self.previous
        # Continue shadow predictions after handoff. Logits are raw. Subsequent
        # history, limiting and jaw regulation use the assisted command.
        proposal = super().get_action(observation)
        self.previous = self.grasp_lift.update(
            q, previous, proposal, self.close, observation["images"]["wrist"], self.step, self.bounds,
            arm_goal=self.chunk[(self.step - 1) % self.stride, :5], decoder=self.grip,
        )
        # Include a wrist-triggered CLOSE in the next prediction's history.
        self.close = self.grasp_lift.phase != "approach"
        return self.previous.copy()

    def _plan(self, task, q, frames):
        rgb = np.stack([resized(frame) for frame in frames])
        state = np.array([[*q, self.close]], dtype=np.float32)
        prediction = self.model([(0, self.tasks.index(task), self.step, rgb, state)])
        if prediction.shape != (1, self.stride, 1, 6) or not np.isfinite(prediction).all():
            raise ValueError("Invalid MT-06 prediction")
        chunk = prediction[0, :, 0]
        if self.on_plan is not None:
            self.on_plan(self.step, self.model.choices[0][-1], rgb, chunk)
        return chunk
