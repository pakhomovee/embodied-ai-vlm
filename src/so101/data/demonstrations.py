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
from .supervision import diagnostics, supervision, visible_labels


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
    valid_lengths: np.ndarray | None = None
    cached_video: tuple[Path, int] | None = None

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
            if "expert_start" in demo.metadata:
                result[-1]["expert_start"] = demo.metadata["expert_start"]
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


def phase_weights(phases):
    n = len(phases)
    _, ids, counts = np.unique(phases, return_inverse=True, return_counts=True)
    return n / (len(counts) * counts[ids])


def sampling_weights(demo, start, keyframes):
    phases = demo.metadata["phases"][start:len(demo.actions)]
    n = len(phases)
    balanced = phase_weights(phases)
    if not keyframes:
        return .5 + .5 * balanced
    change = np.abs(np.diff(demo.actions[:, -1], prepend=demo.states[0, -1])) >= 2
    tick = demo.metadata.get("first_pickup_tick")
    if tick:
        cfg = demo.metadata["config"]
        substeps = cfg["setup"]["scene"]["physics_hz"] // cfg["control_hz"]
        change[(tick - 1) // substeps] = True
    previous = (False, False, False, False)
    held = 0
    for t, row in enumerate(diagnostics(demo)):
        # Older Lift logs only have end-of-command clearance. This approximation
        # selects sampling windows only. Evaluation always counts physics ticks.
        if not tick and "bottom_height_m" in row:
            held = held + 1 if row["grasped"] and row["bottom_height_m"] >= .02 else 0
            change[t] |= held == 15
        current = (row["grasped"], row.get("first_pickup_tick") is not None,
                   row.get("red_supported_by_green", False), row.get("released", False))
        change[t] |= any(a and not b for a, b in zip(current, previous))
        previous = current
    window = np.convolve(change.astype(int), np.ones(11), "full")[5:5+len(change)][start:] > 0
    return .4 + .4 * balanced + .2 * (window / window.mean() if window.any() else 1.)


class DemonstrationDataset(Dataset):
    def __init__(self, demos, targets, size, augment=False, balance_pickup=False, *,
                 horizon=None, history_stride=1, phase_balance=False, keyframes=False,
                 auxiliary=False, strong_augmentation=False, target_weights=None, video_cache_size=5):
        self.demos = demos
        self.targets = targets
        self.size = size
        self.augment = augment
        self.strong_augmentation = strong_augmentation
        self.auxiliary = [supervision(d) for d in demos] if auxiliary else None
        self.horizon = horizon
        self.history_stride = history_stride
        self.target_weights = target_weights
        if target_weights is not None and (not horizon or len(target_weights) != len(demos) or auxiliary):
            raise ValueError("Target weights need one vector per demonstration and a chunk horizon")
        self.labels = []
        self.phase_weights = [] if phase_balance or keyframes else None
        self.index = []
        self.episode_offsets = [0]
        for i, demo in enumerate(demos):
            length = len(demo.actions)
            if target_weights is not None:
                w = target_weights[i]
                if w.shape != (length,) or not np.isfinite(w).all() or np.any(w < 0):
                    raise ValueError("Invalid per-action weights")
            # Keep the learner's prefix for observation history only. Intervention runs
            # always end with a contiguous expert-controlled suffix.
            first = demo.metadata.get("expert_start", 0)
            if not 0 <= first < length:
                raise ValueError("Empty expert supervision")
            if horizon:
                self.labels.append(np.stack([targets.label(a) for a in demo.actions]))
            if self.phase_weights is not None:
                self.phase_weights.extend(sampling_weights(demo, first, keyframes))
            if demo.valid_lengths is not None:
                if (not horizon or self.phase_weights is not None or balance_pickup or auxiliary
                        or demo.valid_lengths.shape != (length,)):
                    raise ValueError("Masked real episodes require uniform chunk sampling")
                self.index.extend((i, t) for t in range(first, length) if demo.valid_lengths[t])
            else:
                self.index.extend((i, t) for t in range(first, length))
            if balance_pickup and self.phase_weights is None:
                start = demo.pickup_phase_start
                if start is None:
                    raise ValueError("Pickup balancing requires pickup prefixes")
                # Balance early approach against the final approach, closure and lift.
                extra = max(0, start - (length - start))
                self.index.extend((i, t) for t in np.linspace(start, length - 1, extra, dtype=int))
            self.episode_offsets.append(len(self.index))
        self.video_cache = OrderedDict()
        self.video_cache_size = video_cache_size

    def __len__(self):
        return len(self.index)

    def video_frames(self, demo):
        key = demo.directory
        if key in self.video_cache:
            self.video_cache.move_to_end(key)
            return self.video_cache[key]
        if demo.cached_video is not None:
            path, start = demo.cached_video
            frames = np.load(path, mmap_mode="r")[start:start+len(demo.actions)]
        elif demo.replay_frames is not None:
            with np.load(demo.replay_frames) as data:
                frames = data["rgb"]
        else:
            frames = self.decode_video(demo)
        self.video_cache[key] = frames
        if demo.cached_video is None and len(self.video_cache) > self.video_cache_size:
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
            exposure = .2 if self.strong_augmentation else .1
            gain = np.random.uniform(1-exposure, 1+exposure, size=shape).astype(np.float32)
            bias = np.random.uniform(-8, 8, size=shape).astype(np.float32)
            inputs["rgb"] = np.clip(inputs["rgb"] * gain + bias, 0, 255).astype(np.uint8)
            if self.strong_augmentation:
                for v in range(len(VIEWS)):
                    quality = np.random.randint(65, 96)
                    sigma = np.random.uniform(0, 4)
                    for pair in inputs["rgb"]:
                        rgb = pair[v].transpose(1, 2, 0)
                        noisy = np.clip(rgb + np.random.normal(0, sigma, rgb.shape), 0, 255).astype(np.uint8)
                        _, buf = cv2.imencode(".jpg", noisy[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, quality])
                        pair[v] = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1].transpose(2, 0, 1)
        if self.horizon is None:
            return inputs, self.targets.label(demo.actions[t])
        length = self.horizon if demo.valid_lengths is None else min(self.horizon, demo.valid_lengths[t])
        valid = self.labels[i][t:t+length]
        padded = np.zeros((self.horizon, 6), dtype=np.float32)
        padded[:len(valid)] = valid
        mask = np.arange(self.horizon) < len(valid)
        if self.target_weights is not None:
            weights = self.target_weights[i][t:t+len(valid)]
            if not weights[0]:
                raise ValueError("Sampler selected an excluded action")
            # A zero ends this segment. Never bridge a gap into another recovery.
            stop = int(np.argmax(weights == 0)) if np.any(weights == 0) else len(weights)
            mask[stop:] = False
            padded[stop:] = 0
            importance = np.zeros(self.horizon, dtype=np.float32)
            importance[:stop] = weights[:stop]
            return inputs, padded, mask, importance
        item = inputs, padded, mask
        if self.auxiliary is not None:
            return *item, visible_labels(self.auxiliary[i][t], current_rgb)
        return item


class VideoBatches:
    """Shuffle within small groups of episodes so video decoding can be reused."""

    def __init__(self, dataset, batch_size, seed):
        self.offsets = dataset.episode_offsets
        self.weights = torch.as_tensor(dataset.phase_weights) if dataset.phase_weights is not None else None
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)
        self.originals = sum("expert_start" not in d.metadata for d in dataset.demos)
        if any("expert_start" not in d.metadata for d in dataset.demos[self.originals:]) or not self.originals:
            raise ValueError("Append corrections after the original demonstrations")

    def __iter__(self):
        remainder = 0
        for group in torch.randperm(self.originals, generator=self.generator).split(4):
            indices = torch.cat([torch.arange(self.offsets[i], self.offsets[i + 1]) for i in group])
            if self.weights is None:
                order = torch.randperm(len(indices), generator=self.generator)
            else:
                order = torch.multinomial(self.weights[indices], len(indices), replacement=True,
                                          generator=self.generator)
            order = indices[order]
            begin = self.offsets[self.originals]
            if begin < self.offsets[-1]:
                # Replace a quarter of starts without changing the baseline update budget.
                count, remainder = divmod(len(order) + remainder, 4)
                if count:
                    # Keep one intervention in the fifth cache slot per video group.
                    # Length-proportional sampling preserves a uniform marginal over starts.
                    sample = torch.randint(begin, self.offsets[-1], (1,), generator=self.generator).item()
                    i = np.searchsorted(self.offsets, sample, side="right") - 1
                    lo, hi = self.offsets[i:i+2]
                    if self.weights is None:
                        replacement = torch.randint(lo, hi, (count,), generator=self.generator)
                    else:
                        replacement = lo + torch.multinomial(self.weights[lo:hi], count, replacement=True,
                                                             generator=self.generator)
                    order[torch.randperm(len(order), generator=self.generator)[:count]] = replacement
            yield from (batch.tolist() for batch in order.split(self.batch_size))
