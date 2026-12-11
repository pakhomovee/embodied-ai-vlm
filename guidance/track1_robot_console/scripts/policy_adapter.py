"""Adapt a Track 1 dummy_eval.py policy to the console's live observations."""

import importlib.util
import sys
from pathlib import Path
from uuid import uuid4

import numpy as np

# Joint position limits in console order. The gripper uses the normalized percentage scale.
JOINT_LIMITS = np.array([
    [-110.0, 110.0],
    [-100.0, 100.0],
    [-97.0, 97.0],
    [-95.0, 95.0],
    [-158.0, 163.0],
    [-10.0, 100.0],
], dtype=np.float32)


class PolicyFileAdapter:
    def __init__(self, path: Path):
        self.path = path
        self.module = None
        self.policy = None
        self.actions = iter(())

    def reset(self, task_name):
        self.actions = iter(())
        self.mode = "dual_arm" if task_name == "sort" else "single_arm"
        if self.module is None:
            name = f"_track1_{uuid4().hex}"
            spec = importlib.util.spec_from_file_location(name, self.path)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module  # Required for classes decorated with dataclass.
            try:
                spec.loader.exec_module(module)
                factory = module.DummyPolicy
                config = module.DummyPolicyConfig
                if not callable(factory) or not callable(config):
                    raise TypeError("DummyPolicy and DummyPolicyConfig must be callable.")
            except BaseException:
                del sys.modules[name]
                raise
            self.module = module
        self.policy = self.module.DummyPolicy(
            config=self.module.DummyPolicyConfig(policy_type=self.mode)
        )
        reset = getattr(self.policy, "reset", None)
        if reset is not None:
            reset()

    def get_action(self, observation, *, strict=False, on_raw=None):
        raw = next(self.actions, None)
        if raw is None:
            state = {side: values.copy() for side, values in observation["state"].items()}
            state["arm"] = state["right_arm"]
            inputs = {
                "images": observation["images"],
                "state": state,
                "prompt": observation["task"]["prompt"],
            }
            predict = getattr(self.policy, "get_action", None)
            if predict is None:
                predict = self.policy.get_actions
            actions = np.asarray(predict(inputs), dtype=np.float32)
            width = 12 if self.mode == "dual_arm" else 6
            if actions.ndim == 1:
                actions = actions[None, :]
            if actions.ndim != 2 or actions.shape[1] != width or not len(actions):
                raise ValueError(f"Submission must return shape ({width},) or (H, {width}) with H >= 1.")
            if not np.isfinite(actions).all():
                raise ValueError("Submission returned non-finite joint targets.")
            self.actions = iter(actions.copy())
            raw = next(self.actions)
        if on_raw is not None:
            on_raw(raw)
        limits = np.tile(JOINT_LIMITS, (2, 1)) if self.mode == "dual_arm" else JOINT_LIMITS
        return np.clip(raw, limits[:, 0], limits[:, 1])
