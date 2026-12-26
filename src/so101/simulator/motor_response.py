"""Optional learned follower response for synchronous TA simulations.

Create a SimDriver after each environment reset. All predictions use CPU
tensors. Only the requested targets and the initial joint readings enter
the model. SAPIEN still handles contacts, the gripper and task scoring.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn


class _Response(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Sequential(
            nn.Linear(57, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU()
        )
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.out = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 5))

    def forward(self, x, state):
        z = self.start(x)
        h, state = self.gru(z, state)
        return self.out(torch.cat((z, h), dim=-1)) * 3.0, state


@lru_cache(maxsize=1)
def _models():
    # Share weights only. Hidden states and command history belong to each episode.
    nets = []
    with np.load(Path(__file__).with_suffix(".npz"), allow_pickle=False) as weights:
        for i in range(2):
            # Avoid consuming the policy's RNG state during layer initialization.
            with torch.device("meta"):
                net = _Response()
            params = {
                k: torch.from_numpy(weights[f"{i}.{k}"]) for k in net.state_dict()
            }
            net.load_state_dict(params, assign=True)
            nets.append(net.requires_grad_(False).eval())
    return tuple(nets)


class _CausalActuator:
    def __init__(self, initial):
        self.nets = _models()
        self.hidden = [None] * len(self.nets)
        self.history = np.repeat(
            np.asarray(initial, dtype=np.float64).reshape(-1, 1, 6), 9, axis=1
        )
        # The calibration distinguishes single right, dual left and dual right.
        self.label = np.eye(3)[[0] if len(self.history) == 1 else [1, 2]]

    @torch.no_grad()
    def predict(self, action):
        self.history[:, :-1] = self.history[:, 1:].copy()
        self.history[:, -1] = action
        # Delayed target + a learned correction from eight recent changes,
        # newest first. The gripper follows the current target directly.
        anchor = self.history[:, -4]
        changes = np.diff(self.history, axis=1)[:, ::-1].reshape(len(anchor), -1)
        x = np.c_[anchor / 60.0, self.label, changes / 3.0]
        x = torch.from_numpy(np.clip(x, -6, 6).astype(np.float32))[:, None]
        preds = []
        for i, net in enumerate(self.nets):
            prediction, self.hidden[i] = net(x, self.hidden[i])
            preds.append(prediction[:, 0].numpy())
        result = self.history[:, -1].copy()
        result[:, :5] = anchor[:, :5] + np.mean(preds, axis=0)
        return result


class SimDriver:
    """Step a freshly reset TA environment at 30 Hz with eight physics ticks."""

    def __init__(self, env):
        if env.done or env.steps or env.physics_ticks:
            raise RuntimeError("Create SimDriver after reset and before the first step")
        if (
            env.config.control_hz != 30
            or env.station.scene.physics_hz != 240
            or env.substeps != 8
            or env.camera_buffer is not None
        ):
            raise ValueError(
                "Motor response requires synchronous 30 Hz control and 240 Hz physics"
            )
        if "ta" not in env.station.arm or env.arms not in (
            ("right",),
            ("left", "right"),
        ):
            raise ValueError(
                "Motor response requires TA calibration and right or left/right arms"
            )
        self.env = env
        self.world = env.world
        self.step_count = 0
        self.drives = [env.drives[side] for side in env.arms]
        self.servo = _CausalActuator(np.stack([d.read() for d in self.drives]))
        self.start = np.stack([d.arm.qpos[d.indices] for d in self.drives])

    def step(self, action, *, observe_tick=None):
        """Take flat absolute targets in degrees and jaw percent, left arm first."""
        e = self.env
        if e.done or e.world is not self.world or e.steps != self.step_count:
            raise RuntimeError("Reset and use a fresh SimDriver for the whole episode")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (6 * len(self.drives),) or not np.isfinite(action).all():
            raise ValueError(f"Expected {6 * len(self.drives)} finite targets")
        action = action.reshape(-1, 6)
        result = self.servo.predict(action)
        end = np.stack(
            [
                d.model_angles(q).astype(self.start.dtype)
                for d, q in zip(self.drives, result, strict=True)
            ]
        )
        delta = end - self.start
        velocity = delta * (e.station.scene.physics_hz / e.substeps)
        velocity[:, 5] = 0.0
        for i, d in enumerate(self.drives):
            result[i, 5] = np.clip(action[i, 5], *d.limits[5])

        e.steps += 1
        self.step_count += 1
        hold_interruptions = set()
        # Match the TA replay's tick convention, including the initial sample.
        for t in range(e.substeps):
            targets = self.start + delta * (t / e.substeps)
            for i, d in enumerate(self.drives):
                targets[i, 5] = (
                    d.gripper_min + (d.gripper_max - d.gripper_min) * result[i, 5] / 100
                )
                for joint, target, vel in zip(
                    d.joints, targets[i], velocity[i], strict=True
                ):
                    joint.set_drive_target(target)
                    joint.set_drive_velocity_target(vel)
            e.world.scene.step()
            e.physics_ticks += 1
            metrics, reason = e.measure_tick()
            if observe_tick is not None:
                observe_tick(metrics, e.physics_ticks)
            hold_interruptions.update(metrics.get("hold_interruptions", ()))
            if reason:
                break
        self.start = end
        terminal = bool(reason)
        truncated = not terminal and e.steps >= e.config.max_steps
        e.done = terminal or truncated
        info = {
            **metrics,
            "applied_action": result.reshape(-1).tolist(),
            "reason": "timeout" if truncated else reason,
            "step": e.steps,
            "physics_ticks": e.physics_ticks,
        }
        if hold_interruptions:
            info["hold_interruptions"] = sorted(hold_interruptions)
        return e.observe(), float(reason == "success"), terminal, truncated, info
