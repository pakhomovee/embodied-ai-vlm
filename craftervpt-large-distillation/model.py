"""Larger symbolic encoder and Tiny policy for Craftax Classic."""

import sys
from hashlib import sha256
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'craftervpt-state-adapter'))
from pipeline import SCHEMA, STATE_SIZE, WEIGHTS, encode_state, install_adapter, load_tiny

MAP_SIZE = 7 * 9 * 21
ARCHITECTURE = 'large-hybrid-v1'


class LargeEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(21, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(64 * 7 * 9, 256), nn.ReLU(),
        )
        self.scalar = nn.Sequential(nn.Linear(STATE_SIZE - MAP_SIZE, 128), nn.ReLU(),
                                    nn.Linear(128, 128), nn.ReLU())
        self.output = nn.Sequential(nn.Linear(384, 256), nn.ReLU(),
                                    nn.Linear(256, 128), nn.ReLU())

    def forward(self, features):
        shape = features.shape[:-1]
        spatial = features[..., :MAP_SIZE].reshape(-1, 7, 9, 21).permute(0, 3, 1, 2)
        scalars = features[..., MAP_SIZE:].reshape(-1, STATE_SIZE - MAP_SIZE)
        x = torch.cat((self.spatial(spatial), self.scalar(scalars)), dim=-1)
        return self.output(x).reshape(*shape, 128)


def new_policy():
    policy = install_adapter(load_tiny(WEIGHTS), LargeEncoder())
    policy.net.requires_grad_(True)
    policy.pi_head.requires_grad_(True)
    return policy


def load_policy(path):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if (saved['schema'] != SCHEMA or saved['architecture'] != ARCHITECTURE
            or saved['teacher'] != sha256(WEIGHTS.read_bytes()).hexdigest()):
        raise ValueError('Incompatible checkpoint')
    policy = new_policy()
    policy.load_state_dict(saved['policy'])
    return policy.eval().requires_grad_(False)
