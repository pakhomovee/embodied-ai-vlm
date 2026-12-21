"""Reduce home Lift inference time without changing TA observation timing."""

import torch


class RollingVision(torch.nn.Module):
    """Cache only the independent image encoder. The wrist adapter still sees all states."""

    def __init__(self, base):
        super().__init__()
        self.base = base
        self.pixels = self.features = None

    def images(self, rgb):
        # History is [batch, time, view, height, width, channels]. The first
        # plan pads with copies of frame 1. Check the actual overlap on every call.
        if self.pixels is not None and torch.equal(self.pixels, rgb[:, :-1]):
            features = torch.cat((self.features, self.base.images(rgb[:, -1:])), dim=1)
        else:
            features = self.base.images(rgb)
        self.pixels = rgb[:, 1:].clone()
        self.features = features[:, 1:]
        return features

    def decode(self, *args, **kwargs):
        return self.base.decode(*args, **kwargs)
