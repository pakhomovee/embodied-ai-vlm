"""Adapt the pinned, pre-action SO-101 recordings to LeRobot ACT batch fields."""
from pathlib import Path

from lerobot.utils.constants import ACTION, IMAGENET_STATS, OBS_STATE
import numpy as np
import torch

from so101.policy.lerobot_act import CAMERAS, observations
from .alignment import prepare_split
from .demonstrations import DemonstrationDataset, manifest, split_demos
from .lerobot_demos import load_sim_demos


def load_splits(root, task, targets, size, output, cap_demos=None):
    demos = load_sim_demos(Path(root) / "sim" / task, task, targets)
    if not all(d.metadata.get("prepared") for d in demos):
        raise ValueError("H0 requires the curated simulation release")
    splits = split_demos(demos, .2, 42)
    data = manifest(*splits)
    entries = {row["episode"]: row for row in data["episodes"]}
    train, val = [prepare_split(group, entries, targets, None, size, output) for group in splits]
    if cap_demos:
        from .cap_expert import CAP_CONTROLLER

        if (task != "lift" or len(train) + len(val) != cap_demos or
                not all(d.metadata.get("controller") == CAP_CONTROLLER and d.metadata["criterion"] == "hold"
                        and d.metadata["reset"]["spawn"]["specimen"] == "shampoo_cap" for d in train + val)):
            raise ValueError("Expected verified shampoo cap demonstrations")
    elif (len(train), len(val)) != {"lift": (31, 9), "stack": (40, 10)}[task]:
        raise ValueError("H0 split changed")
    return train, val, data


def training_stats(train):
    stats = {key: {k: torch.tensor(v) for k, v in IMAGENET_STATS.items()} for key in CAMERAS}
    for key, field in ((OBS_STATE, "states"), (ACTION, "actions")):
        values = torch.from_numpy(np.concatenate([getattr(d, field) for d in train]))
        stats[key] = {"mean": values.mean(0), "std": values.std(0, correction=0).clamp_min(1e-6)}
    return stats


class ACTFrames:
    """Keep both views in host RAM. Only sampled batches move to the GPU."""

    @staticmethod
    def rgb_shape(count, size):
        return count, len(CAMERAS), 3, size[1], size[0]

    def __init__(self, demos, size, horizon, *, split="train"):
        self.states = torch.from_numpy(np.concatenate([d.states for d in demos]))
        self.actions = torch.from_numpy(np.concatenate([d.actions for d in demos]))
        lengths = torch.tensor([len(d.actions) for d in demos])
        self.ends = lengths.cumsum(0).repeat_interleave(lengths)
        self.starts = torch.zeros(len(self.states), dtype=torch.bool)
        self.starts[lengths.cumsum(0) - lengths] = True
        self.offsets = torch.arange(horizon)
        decoder = DemonstrationDataset(demos, None, size)
        self.demos, self.index = demos, decoder.index
        self.rgb = torch.empty(self.rgb_shape(len(self.states), size), dtype=torch.uint8, device="cpu")
        # A NumPy view lets the decoder fill the same allocation one episode at a time.
        frames = self.rgb.numpy()
        start = 0
        for i, demo in enumerate(demos, 1):
            end = start + len(demo.actions)
            frames[start:end] = decoder.decode_video(demo)
            start = end
            if i % 10 == 0 or i == len(demos):
                print(f"{split}: decoded {i}/{len(demos)} episodes", flush=True)

    def __len__(self):
        return len(self.states)

    def batch(self, indices, device):
        raw = observations(self.rgb.index_select(0, indices), self.states[indices], device)
        future = indices[:, None] + self.offsets
        end = self.ends[indices, None]
        # LeRobot repeats the last action for padding. True means ignore that offset.
        raw[ACTION] = self.actions[future.minimum(end - 1)]
        raw["action_is_pad"] = future >= end
        return raw

    def previous(self, indices):
        return torch.where(self.starts[indices, None], self.states[indices], self.actions[(indices - 1).clamp_min(0)])
