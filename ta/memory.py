"""Separate frame resampler and gated decoder cross-attention (bounded recomputation mode)."""

from collections import OrderedDict

import torch
from torch import nn


class FrameMemory(nn.Module):
    def __init__(self, width, count, depth):
        super().__init__()
        self.projection = nn.Linear(width, 128)
        self.queries = nn.Parameter(torch.randn(count, 128) * 0.02)
        self.time = nn.Parameter(torch.randn(3, 128) * 0.02)
        self.resample = nn.MultiheadAttention(128, 4, batch_first=True)
        self.layers = nn.ModuleDict({str(i): Gate(width) for i in range(3, depth, 4)})
        if not self.layers:
            self.layers[str(depth - 1)] = Gate(width)
        self.current = None
        self.cache = OrderedDict()

    def compress(self, features):
        x = self.projection(features.float())
        q = self.queries.expand(len(x), -1, -1)
        return self.resample(q, x, x, need_weights=False)[0]

    def set_frames(self, features, keys=None):
        if keys is not None and torch.is_inference_mode_enabled():
            rows = []
            for key, frame in zip(keys, features):
                if key not in self.cache:
                    self.cache[key] = self.compress(frame[None])[0]
                self.cache.move_to_end(key)
                rows.append(self.cache[key])
                if len(self.cache) > 64:
                    self.cache.popitem(last=False)
            resampled = torch.stack(rows)
        else:
            resampled = self.compress(features)
        memory = resampled + self.time[-len(features) :, None]
        self.current = memory.flatten(0, 1)[None]

    def attach(self, layers):
        for i, gate in self.layers.items():

            def cross(layer, args, out, gate=gate):
                h = out[0] if isinstance(out, tuple) else out
                result = gate(h, self.current)
                return (result, *out[1:]) if isinstance(out, tuple) else result

            layers[int(i)].register_forward_hook(cross)


class Gate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, 128)
        self.cross = nn.MultiheadAttention(128, 4, batch_first=True)
        self.out = nn.Linear(128, width)
        self.gate = nn.Parameter(torch.tensor(0.01))

    def forward(self, h, memory):
        q = self.query(self.norm(h.float()))
        x = self.cross(q, memory, memory, need_weights=False)[0]
        return h + (self.gate.tanh() * self.out(x)).to(h.dtype)
