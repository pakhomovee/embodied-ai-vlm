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

from .motor_driver import SimDriver
from .motor_tracking import TrackingHistory

__all__ = ["SimDriver"]


class _Response(nn.Module):
    def __init__(self, inputs=57):
        super().__init__()
        self.start = nn.Sequential(
            nn.Linear(inputs, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU()
        )
        self.gru = nn.GRU(64, 64, batch_first=True)
        self.out = nn.Sequential(nn.Linear(128, 64), nn.SiLU(), nn.Linear(64, 5))

    def forward(self, x, state):
        z = self.start(x)
        h, state = self.gru(z, state)
        return self.out(torch.cat((z, h), dim=-1)) * 3.0, state


@lru_cache(maxsize=2)
def _models(tracking=False):
    # Share weights only. Hidden states and command history belong to each episode.
    nets = []
    filename = "motor_tracking.npz" if tracking else "motor_response.npz"
    with np.load(Path(__file__).with_name(filename), allow_pickle=False) as weights:
        for i in range(2):
            # Avoid consuming the policy's RNG state during layer initialization.
            with torch.device("meta"):
                net = _Response(90 if tracking else 57)
            params = {
                k: torch.from_numpy(weights[f"{i}.{k}"]) for k in net.state_dict()
            }
            net.load_state_dict(params, assign=True)
            nets.append(net.requires_grad_(False).eval())
    return tuple(nets)


class _CausalActuator:
    def __init__(self, initial, *, tracking=False):
        self.nets = _models(tracking)
        self.hidden = [None] * len(self.nets)
        self.history = np.repeat(
            np.asarray(initial, dtype=np.float64).reshape(-1, 1, 6), 9, axis=1
        )
        # The calibration distinguishes single right, dual left and dual right.
        self.label = np.eye(3)[[0] if len(self.history) == 1 else [1, 2]]
        self.tracker = TrackingHistory(self.history[:, 0]) if tracking else None

    @torch.no_grad()
    def predict(self, action):
        self.history[:, :-1] = self.history[:, 1:].copy()
        self.history[:, -1] = action
        # Delayed target + a learned correction from eight recent changes,
        # newest first. Both modes use the same command clock.
        anchor = self.history[:, -4]
        if self.tracker is None:
            changes = np.diff(self.history, axis=1)[:, ::-1].reshape(len(anchor), -1)
            x = np.c_[anchor / 60.0, self.label, changes / 3.0]
            jaw = self.history[:, -1, 5]
        else:
            x, jaw = self.tracker.advance(self.history, self.label)
        x = torch.from_numpy(np.clip(x, -6, 6).astype(np.float32))[:, None]
        preds = []
        for i, net in enumerate(self.nets):
            prediction, self.hidden[i] = net(x, self.hidden[i])
            preds.append(prediction[:, 0].numpy())
        result = self.history[:, -1].copy()
        result[:, :5] = anchor[:, :5] + np.mean(preds, axis=0)
        result[:, 5] = jaw
        return result
