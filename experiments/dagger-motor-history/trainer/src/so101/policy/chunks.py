"""Chunk coordinates. All interfaces to the existing adapter use normalized absolute targets."""
from collections import deque

import numpy as np
import torch
from torch import nn

LINEAR_ARM = ("linear_absolute", "measured_relative")


def training_statistics(demos, targets):
    """Fit ACT normalizers in the same [-1,1] coordinates as stack_input and BC labels."""
    result = {}
    for key in ("states", "actions"):
        values = np.concatenate([getattr(d, key)[d.metadata.get("expert_start", 0):] for d in demos])
        values = 2 * (values - targets.lower) / targets.span - 1
        result[key] = {"mean": values.mean(axis=0).tolist(),
                       "std": values.std(axis=0).clip(min=1e-4).tolist()}
    return result


class ActionCodec(nn.Module):
    """Decode all offsets from one causal reference before queueing or ensembling."""

    def __init__(self, targets, model):
        super().__init__()
        kind = model.get("action_representation", "absolute")
        if kind not in ("absolute", "relative", "hybrid", *LINEAR_ARM):
            raise ValueError(f"Unknown action representation: {kind}")
        stats = model.get("statistics")
        if stats and kind != "absolute":
            raise ValueError("ACT expects absolute targets")
        self.measured = kind == "measured_relative"
        self.relative = kind in ("relative", "hybrid") or self.measured
        self.absolute_gripper = kind == "hybrid" or self.measured
        self.identity = not self.relative and not stats
        if self.measured:
            # Measured lag can exceed a command slew. Keep the original normalized units.
            self.scale = 1.
        elif self.relative:
            steps = torch.arange(1, model["horizon"] + 1, dtype=torch.float32)[:, None]
            scale = (steps * torch.tensor(targets.slew) / torch.tensor(targets.span)).clamp(max=1) * 2
            if self.absolute_gripper:
                scale[:, -1] = 1
            self.register_buffer("scale", scale)
        elif stats:
            self.register_buffer("scale", torch.tensor(stats["actions"]["std"]))
            self.register_buffer("mean", torch.tensor(stats["actions"]["mean"]))

    def origin(self, joints):
        if not self.relative:
            return self.mean
        anchor = joints[:, 1:2, :] if self.measured else joints[:, -1:, :]
        if self.absolute_gripper:
            anchor = anchor.clone()
            anchor[..., -1] = 0
        return anchor

    def encode(self, absolute, joints):
        return absolute if self.identity else (absolute - self.origin(joints)) / self.scale

    def decode(self, values, joints):
        return values if self.identity else self.origin(joints) + self.scale * values


class TemporalEnsemble:
    """Combine absolute proposals for the current tick, oldest prediction first."""

    def __init__(self, horizon, coefficient):
        if horizon < 1 or not np.isfinite(coefficient) or coefficient < 0:
            raise ValueError("Invalid temporal ensemble settings")
        self.chunks = deque(maxlen=horizon)
        self.weights = np.exp(-coefficient * np.arange(horizon))

    def push(self, chunk):
        self.chunks.append(chunk)
        n = len(self.chunks)
        now = np.stack([plan[n - i - 1] for i, plan in enumerate(self.chunks)])
        return np.average(now, axis=0, weights=self.weights[:n]).astype(np.float32)
