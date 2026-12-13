"""Indexed LeRobot v3 rows, grouped by reset seed for BC."""
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from so101.policy.observation import VIEWS, resize_views, stack_input
from .recording import LIFT_DEMO_STEP_LIMIT


@dataclass
class Demonstration:
    directory: Path
    metadata: dict
    states: np.ndarray
    actions: np.ndarray
    digest: str
    videos: dict | None = None
    diagnostics: Path | None = None
    pickup_phase_start: int | None = None
    replay_frames: Path | None = None

    @property
    def seed(self):
        return int(self.metadata["reset"]["seed"])


def eligible(meta, task):
    return (meta["task"] == task and meta["outcome"] == "success"
            and meta["source"] in {"leader", "keyboard", "hold_replay", "bc_replay"}
            and (task != "lift" or meta["steps"] <= LIFT_DEMO_STEP_LIMIT))


def remove_replaced(demos):
    # A successful hold replay already contains its parent approach and lift frames.
    parents = {demo.metadata.get("parent_episode") for demo in demos}
    return [demo for demo in demos if demo.directory.name not in parents]


def split_demos(demos, validation_fraction, seed):
    seeds = sorted({demo.seed for demo in demos})
    if len(seeds) < 2 or not 0 < validation_fraction < 1:
        raise ValueError("BC needs at least two distinct demonstration seeds and a validation fraction in (0, 1)")
    # Some recorder seeds exceed int64, so shuffle indices rather than casting the seeds.
    order = np.random.default_rng(seed).permutation(len(seeds))
    count = min(len(seeds) - 1, max(1, round(len(seeds) * validation_fraction)))
    validation = {seeds[idx] for idx in order[:count]}
    return ([demo for demo in demos if demo.seed not in validation],
            [demo for demo in demos if demo.seed in validation])


def manifest(train, validation):
    result = []
    for split, demos in (("train", train), ("validation", validation)):
        for demo in demos:
            result.append({"episode": demo.directory.name, "seed": demo.seed, "split": split,
                           "source": demo.metadata["source"], "steps": len(demo.actions),
                           "outcome": demo.metadata["outcome"],
                           "parent_episode": demo.metadata.get("parent_episode"),
                           "collection_config": demo.metadata["config"],
                           "metadata_and_rows_sha256": demo.digest})
            if demo.metadata.get("recovery"):
                result[-1]["recovery"] = demo.metadata["recovery"]
    return {"version": 1, "episodes": result}


def stack_pickup_prefixes(demos, max_steps):
    """Audit the original commands. BC separately verifies the deployment adapter."""
    from .alignment import pickup_prefix, replay_demo

    prefixes = []
    for demo in demos:
        if demo.metadata.get("format_version", 1) < 2:
            demo = replay_demo(demo, targets=None, pickup_limit=max_steps)
            if demo is None:
                continue
        prefix = pickup_prefix(demo, max_steps)
        if prefix is not None:
            prefixes.append(prefix)
    return prefixes


class DemonstrationDataset(Dataset):
    def __init__(self, demos, targets, size, augment=False, balance_pickup=False, *,
                 horizon=None, history_stride=1, phase_balance=False):
        self.demos = demos
        self.targets = targets
        self.size = size
        self.augment = augment
        self.horizon = horizon
        self.history_stride = history_stride
        self.labels = []
        self.phase_weights = [] if phase_balance else None
        self.index = []
        self.episode_offsets = [0]
        for i, demo in enumerate(demos):
            length = len(demo.actions)
            if horizon:
                self.labels.append(np.stack([targets.label(a) for a in demo.actions]))
            if phase_balance:
                phases = demo.metadata["phases"][:length]
                _, ids, counts = np.unique(phases, return_inverse=True, return_counts=True)
                # Blend uniform time sampling with equal mass for each phase of this episode.
                self.phase_weights.extend(.5 + .5 * length / (len(counts) * counts[ids]))
            self.index.extend((i, t) for t in range(length))
            if balance_pickup and not phase_balance:
                start = demo.pickup_phase_start
                if start is None:
                    raise ValueError("Pickup balancing requires pickup prefixes")
                # Balance early approach against the final approach, closure and lift.
                extra = max(0, start - (length - start))
                self.index.extend((i, t) for t in np.linspace(start, length - 1, extra, dtype=int))
            self.episode_offsets.append(len(self.index))
        self.video_cache = OrderedDict()

    def __len__(self):
        return len(self.index)

    def video_frames(self, demo):
        key = demo.directory
        if key in self.video_cache:
            self.video_cache.move_to_end(key)
            return self.video_cache[key]
        if demo.replay_frames is not None:
            with np.load(demo.replay_frames) as data:
                frames = data["rgb"]
        else:
            frames = self.decode_video(demo)
        self.video_cache[key] = frames
        if len(self.video_cache) > 4:
            self.video_cache.popitem(last=False)
        return frames

    def decode_video(self, demo):
        key = demo.directory
        captures = {role: cv2.VideoCapture(str(demo.videos[role][0])) for role in VIEWS}
        try:
            width, height = self.size
            frames = np.empty((len(demo.actions), len(VIEWS), 3, height, width), dtype=np.uint8)
            for role, capture in captures.items():
                start = demo.videos[role][1]
                if not capture.isOpened() or (start and not capture.set(cv2.CAP_PROP_POS_FRAMES, start)):
                    raise ValueError(f"Cannot open video for {key}: {role}")
            for t in range(len(frames)):
                images = {}
                for role, capture in captures.items():
                    ok, bgr = capture.read()
                    if not ok:
                        raise ValueError(f"Missing video frame {t} for {key}: {role}")
                    images[role] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                frames[t] = resize_views(images, self.size)
        finally:
            for capture in captures.values():
                capture.release()
        return frames

    def __getitem__(self, index):
        i, t = self.index[index]
        demo = self.demos[i]
        previous = max(0, t - self.history_stride)
        frames = self.video_frames(demo)
        current_rgb, previous_rgb = frames[t], frames[previous]
        previous_target = demo.actions[t-1] if t else demo.states[0]
        inputs = stack_input((previous_rgb, demo.states[previous]), (current_rgb, demo.states[t]),
                             previous_target, self.targets)
        if self.augment:
            # One transform per view, shared across the two observations.
            shape = (1, len(VIEWS), 1, 1, 1)
            gain = np.random.uniform(0.9, 1.1, size=shape).astype(np.float32)
            bias = np.random.uniform(-8, 8, size=shape).astype(np.float32)
            inputs["rgb"] = np.clip(inputs["rgb"] * gain + bias, 0, 255).astype(np.uint8)
        if self.horizon is None:
            return inputs, self.targets.label(demo.actions[t])
        valid = self.labels[i][t:t+self.horizon]
        padded = np.zeros((self.horizon, 6), dtype=np.float32)
        padded[:len(valid)] = valid
        return inputs, padded, np.arange(self.horizon) < len(valid)


class VideoBatches:
    """Shuffle within small groups of episodes so video decoding can be reused."""

    def __init__(self, dataset, batch_size, seed):
        self.offsets = dataset.episode_offsets
        self.weights = torch.as_tensor(dataset.phase_weights) if dataset.phase_weights is not None else None
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        for group in torch.randperm(len(self.offsets) - 1, generator=self.generator).split(4):
            indices = torch.cat([torch.arange(self.offsets[i], self.offsets[i + 1]) for i in group])
            if self.weights is None:
                order = torch.randperm(len(indices), generator=self.generator)
            else:
                order = torch.multinomial(self.weights[indices], len(indices), replacement=True,
                                          generator=self.generator)
            yield from (batch.tolist() for batch in indices[order].split(self.batch_size))
