"""MT-06 round 76 with hypothesis B. Selected by the TA console as a policy file."""

import hashlib
import importlib.util
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

MODEL_REPO = "StanleyYang/so101-multitask-22854fb2"
RELEASE_REVISION = "a6dcfc5df6d07830942736141e9bac1089a805e3"
HERE = Path(__file__).resolve().parent
RELEASE = HERE / "mt06"
if not RELEASE.is_dir():
    RELEASE = HERE.parent.parent / "runs/mt06" / RELEASE_REVISION[:8]

DIGESTS = {
    "config.json": "2915b683776301cb8166e8c244f44c50db12f3ed8cd087bb133a1dd4e42d28d1",
    "model.safetensors": "259f3bf59a2f2626ed8bbc957af33fe3adae80e7c90ecd9b478174771e65184d",
    "modeling_so101.py": "fbebf4eb333af9ae10e985573a0c148b198aaf4c577883fc945a250aacd0aa5e",
    "gripper.py": "4941364c7c9bcec856bd5ee4450bc98ac456fd71a0dd8acab98da736bf0cabc9",
}
PROMPTS = {
    "lift the cube": "lift",
    "lift up the red cube": "lift",
    "stack the red cube on the green cube": "stack",
    "sort the cubes by color": "sort",
}
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
# configs/setup/ta_fixed.yaml, in follower order. Gripper stays in percent.
B = {
    "right_arm": [
        -1.5086845669148663,
        1.932497789223178,
        -10.907224185092067,
        -2.3681138712829455,
        0.5826891444627567,
        0.0,
    ],
    "left_arm": [
        -2.930968150881945,
        -0.7961877810930895,
        -5.558422125019749,
        0.2267456256098602,
        -0.12274192504435065,
        0.0,
    ],
}


def verify_release():
    for name, digest in DIGESTS.items():
        with (RELEASE / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected MT-06 round 76 file: {name}")


def _module(name, folder=RELEASE):
    spec = importlib.util.spec_from_file_location(name, folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load():
    verify_release()
    device = os.getenv("MT06_DEVICE", "cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(3)
    model = _module("modeling_so101").load_policy(RELEASE, device=device)
    return (
        model,
        _module("gripper").BinaryGripper(),
        json.loads((RELEASE / "config.json").read_text()),
    )


def _lift_scale():
    # Console v2 omits the scale callback for Lift only.
    if "--simulate" in sys.argv:
        from console_simulation import SIMULATED_SPANS

        spans = SIMULATED_SPANS["right_arm"]
    elif path := os.getenv("MT06_LIFT_PROFILE"):
        profile = json.loads(Path(path).expanduser().read_text())
        spans = [profile[j]["range_max"] - profile[j]["range_min"] for j in JOINTS]
    else:
        spans = (2588, 2392, 2238, 2394, 3833)
        print(
            "MT-06 normalized Lift assumes the paired TA right profile. "
            "Set MT06_LIFT_PROFILE for other ranges or use degree mode.",
            flush=True,
        )
    return np.r_[np.asarray(spans, dtype=float) * (360 / 4095 / 200), 1.0]


@dataclass
class DummyPolicyConfig:
    policy_type: str = "single_arm"
    episode_seed: int = 9_000_000


class DummyPolicy:
    """Return one absolute target per observation for per-tick jaw feedback."""

    def __init__(self, config, *, load=None, alignment=None):
        if os.getenv("SO101_SCAN"):
            raise ValueError(
                "Use calibrate.py for the scan. Clear SO101_SCAN before evaluation."
            )
        profile = alignment or os.getenv("SO101_ALIGNMENT")
        self.alignment = (
            _module("calibrate", HERE).Alignment(Path(profile).expanduser())
            if profile
            else None
        )
        if config.policy_type not in ("single_arm", "dual_arm"):
            raise ValueError("Expected single_arm or dual_arm")
        dual = config.policy_type == "dual_arm"
        self.sides = ("left_arm", "right_arm") if dual else ("right_arm",)
        self.views = (
            ("front", "left_wrist", "right_wrist") if dual else ("front", "wrist")
        )
        self.offset = np.array([B[s] for s in self.sides], dtype=np.float32)
        if self.alignment is not None:
            angles = self.alignment.fitted_angles(self.sides)
            if angles is not None:
                # The fitter returns absolute corrections, including its prior.
                # Neither roll nor gripper is observable in the four-angle solve.
                self.offset[:, :4] = angles
            source = "fitted first four, B roll" if angles is not None else "front only, B angles"
            if self.alignment.home is True:
                self.offset[:, 4] = 0
                source = "home fit, unchanged roll"
            for side, row in zip(self.sides, self.offset, strict=True):
                print(f"MT-06 {side} ({source}) degrees {row[:5].round(4)}", flush=True)
        self.seed = config.episode_seed
        self.model, self.gripper, cfg = (load or _load)()
        self.tasks = cfg["tasks"]
        self.stride = cfg["stride"]
        self.lo, self.hi, self.slew = (
            np.array(cfg["targets"][k]) for k in ("lower", "upper", "slew")
        )
        self.normalized = False
        self.scales = None
        self.reset()

    def reset(self, **kwargs):
        self.model.start_episode(0, seed=self.seed)
        self.step = 0
        self.task = self.plan = self.previous = None
        self.close = np.zeros(len(self.sides), dtype=bool)

    def enable_normalized(self):
        if self.step:
            raise ValueError("Reset before changing units")
        # Use the console's exact float32 encoder rounding on both boundaries.
        if (HERE / "joint_units.py").is_file():
            self.units = _module("joint_units", HERE)
        else:
            import joint_units

            self.units = joint_units
        self.normalized = True

    def set_normalized_scales(self, scales):
        if self.step or not self.normalized:
            raise ValueError("Configure normalized scales before the first action")
        rows = np.array([scales[s] for s in self.sides], dtype=float)
        if (
            rows.shape != self.offset.shape
            or not np.isfinite(rows).all()
            or np.any(rows[:, :5] <= 0)
            or np.any(rows[:, :5] > 1.8 + 1e-7)
            or np.any(rows[:, 5] != 1)
        ):
            raise ValueError("Invalid follower scales in degrees per normalized unit")
        self.scales = rows

    def _feedback(self, observation, task):
        state = observation["state"]
        values = np.asarray([state[s] for s in self.sides], dtype=np.float32)
        if (
            values.shape != self.offset.shape
            or not np.isfinite(values).all()
            or np.any((values[:, 5] < 0) | (values[:, 5] > 100))
        ):
            raise ValueError(
                "Expected five finite joint positions and jaw percent per arm"
            )
        if self.normalized:
            if self.scales is None:
                if task != "lift":
                    raise ValueError(
                        "Normalized Stack and Sort require the console's follower scales"
                    )
                if self.alignment is not None and self.alignment.home is True:
                    scale = np.r_[self.alignment.spans * (360 / 4095 / 200), 1.]
                else:
                    scale = _lift_scale()
                self.set_normalized_scales({"right_arm": scale})
            if np.any(np.abs(values[:, :5]) > 100):
                raise ValueError("Normalized input outside [-100, 100]")
            values = np.stack(
                [
                    self.units.normalized_to_degrees(q, k)
                    for q, k in zip(values, self.scales, strict=True)
                ]
            )
        return values

    def _predict(self, observation, degrees, q):
        images = observation["images"]
        for view in self.views:
            frame = images[view]
            if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
                raise ValueError(f"Expected 640x480 uint8 RGB for {view}")
        if self.alignment is not None:
            images = self.alignment.apply(
                self.task, images, dict(zip(self.sides, degrees, strict=True))
            )
        frames = [
            cv2.resize(images[v], (192, 144), interpolation=cv2.INTER_AREA)
            for v in self.views
        ]
        state = np.column_stack((q, self.close)).astype(np.float32)
        request = (0, self.tasks.index(self.task), self.step, np.stack(frames), state)
        plan = self.model([request])[0]
        if (
            plan.shape != (self.stride, len(self.sides), 6)
            or not np.isfinite(plan).all()
        ):
            raise ValueError("Invalid MT-06 plan")
        return plan

    def _row(self, observation, degrees, q):
        index = self.step % self.stride
        if index == 0:
            self.plan = self._predict(observation, degrees, q)
        return self.plan[index]

    def _jaw_target(self, arm, previous, measured, close):
        return self.gripper.target(previous, measured, close=close, step=self.step)

    @torch.inference_mode()
    def get_action(self, observation):
        task = PROMPTS.get(observation["prompt"])
        if (
            task is None
            or (task == "sort") != (len(self.sides) == 2)
            or self.task not in (None, task)
        ):
            raise ValueError("Unexpected task, arm layout or missing reset")
        degrees = self._feedback(observation, task)
        q = degrees + self.offset
        self.task = task
        row = self._row(observation, degrees, q)
        close = row[:, 5] > 0
        prev = q if self.previous is None else self.previous
        # A recorded start can be outside the model's training envelope after
        # adding B. Approach that envelope within the per-command slew limit.
        cmd = np.clip(row, self.lo, self.hi)
        for i, intent in enumerate(close):
            cmd[i, 5] = self._jaw_target(i, prev[i, 5], q[i, 5], intent)

        cmd = np.clip(cmd, prev - self.slew, prev + self.slew)
        # Mirror v2's limits so the next slew calculation uses the bounded target.
        follower = (cmd - self.offset).astype(np.float32)
        follower = np.clip(
            follower, [-110, -100, -97, -95, -158, 0], [110, 100, 97, 95, 163, 100]
        ).astype(np.float32)
        if self.normalized:
            follower[:, :5] = np.clip(
                follower[:, :5], -100 * self.scales[:, :5], 100 * self.scales[:, :5]
            )
        bounded = follower + self.offset
        if np.any(abs(bounded - prev) > self.slew + 1e-4):
            raise ValueError("No target within both joint and slew limits")
        if self.normalized:
            follower = np.stack(
                [
                    self.units.degrees_to_normalized(q, k)
                    for q, k in zip(follower, self.scales, strict=True)
                ]
            )
        self.previous = bounded
        self.close = close
        self.step += 1
        return follower.ravel()

    get_actions = get_action
