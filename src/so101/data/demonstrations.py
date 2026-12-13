"""Indexed rows from the recorder, grouped by reset seed for BC."""
from collections import OrderedDict
from dataclasses import dataclass, replace
import gzip
import hashlib
from itertools import islice
import json
from math import ceil
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from so101.actuator.targets import JOINTS, vector
from so101.policy.observation import PROMPTS, VIEWS, resize_views, stack_input
from so101.simulator.pickup import PICKUP_DWELL_S, PICKUP_HEIGHT_M, PickupTracker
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

    @property
    def seed(self):
        return int(self.metadata["reset"]["seed"])


def eligible(meta, task):
    return (meta["task"] == task and meta["outcome"] == "success"
            and meta["source"] in {"leader", "keyboard", "hold_replay"}
            and (task != "lift" or meta["steps"] <= LIFT_DEMO_STEP_LIMIT))


def remove_replaced(demos):
    # A successful hold replay already contains its parent approach and lift frames.
    parents = {demo.metadata.get("parent_episode") for demo in demos}
    return [demo for demo in demos if demo.directory.name not in parents]


def load_demos(root, task, targets, excluded=()):
    excluded = set(excluded)
    demos = []
    for path in sorted(Path(root).glob(f"{task}-*/episode.json")):
        if path.parent.name.endswith(".partial") or path.parent.name in excluded:
            continue
        meta_bytes = path.read_bytes()
        meta = json.loads(meta_bytes)
        if not eligible(meta, task):
            continue
        try:
            if tuple(meta["joint_order"]) != JOINTS or meta["prompt"] != PROMPTS[task]:
                raise ValueError("unexpected joint order or prompt")
            if meta["config"]["control_hz"] != 30:
                raise ValueError("expected recorded targets at 30 Hz")
            row_bytes = (path.parent / "steps.jsonl").read_bytes()
            rows = [json.loads(line) for line in row_bytes.splitlines()]
            if (not rows or len(rows) != meta["steps"] or meta["frames"] != len(rows) + 1
                    or [row["frame"] for row in rows] != list(range(len(rows)))):
                raise ValueError("frame and transition indices disagree")
            for role in VIEWS:
                files = {p.name for p in (path.parent / role).glob("*.png")}
                if files != {f"{i:06}.png" for i in range(len(rows) + 1)}:
                    raise ValueError(f"{role} image sequence is incomplete")
            states = np.stack([vector(row["state"]["right_arm"]) for row in rows])
            actions = np.stack([vector(row["applied_action"]) for row in rows])
            for action in actions:
                targets.label(action)
        except (KeyError, OSError, ValueError) as error:
            raise ValueError(f"{path.parent}: {error}") from error
        digest = hashlib.sha256(meta_bytes + row_bytes).hexdigest()
        demos.append(Demonstration(path.parent, meta, states, actions, digest))

    return remove_replaced(demos)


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
    return {"version": 1, "episodes": result}


def stack_pickup_prefixes(demos, max_steps):
    """Keep the recorded approach through the first sustained red pickup."""
    prefixes = []
    for demo in demos:
        path = demo.diagnostics or demo.directory / "steps.jsonl"
        opener = gzip.open if path.suffix == ".gz" else open
        hz = demo.metadata["config"]["control_hz"]
        dwell_frames = ceil(PICKUP_DWELL_S * hz)
        limit = min(max_steps, len(demo.actions))
        grasp_start = None
        streak = 0
        with opener(path, "rt", encoding="utf-8") as stream:
            count = 0
            for frame, line in enumerate(islice(stream, limit)):
                row = json.loads(line)
                if row["frame"] != frame:
                    raise ValueError(f"Misaligned demonstration diagnostics: {path}")
                count = frame + 1
                if not row["grasped"]:
                    grasp_start = None
                    streak = 0
                    continue
                if grasp_start is None:
                    grasp_start = frame
                streak = streak + 1 if PickupTracker.height(row) >= PICKUP_HEIGHT_M else 0
                if streak >= dwell_frames:
                    start = max(0, grasp_start - dwell_frames)
                    prefixes.append(replace(demo, states=demo.states[:count], actions=demo.actions[:count],
                                            pickup_phase_start=start))
                    break
            else:
                if count < limit:
                    raise ValueError(f"Incomplete demonstration diagnostics: {path}")
    return prefixes


class DemonstrationDataset(Dataset):
    def __init__(self, demos, targets, size, augment=False, balance_pickup=False):
        self.demos = demos
        self.targets = targets
        self.size = size
        self.augment = augment
        self.index = []
        self.episode_offsets = [0]
        for i, demo in enumerate(demos):
            length = len(demo.actions)
            self.index.extend((i, t) for t in range(length))
            if balance_pickup:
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

    def frame(self, demo, t):
        images = {}
        for role in VIEWS:
            path = demo.directory / role / f"{t:06}.png"
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Unreadable demonstration image: {path}")
            images[role] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return resize_views(images, self.size)

    def video_frames(self, demo):
        key = demo.directory
        if key in self.video_cache:
            self.video_cache.move_to_end(key)
            return self.video_cache[key]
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
        self.video_cache[key] = frames
        if len(self.video_cache) > 4:
            self.video_cache.popitem(last=False)
        return frames

    def __getitem__(self, index):
        i, t = self.index[index]
        demo = self.demos[i]
        previous = max(0, t - 1)
        if demo.videos is None:
            current_rgb = self.frame(demo, t)
            previous_rgb = self.frame(demo, previous) if t else current_rgb
        else:
            frames = self.video_frames(demo)
            current_rgb, previous_rgb = frames[t], frames[previous]
        previous_target = demo.actions[previous] if t else demo.states[0]
        inputs = stack_input((previous_rgb, demo.states[previous]), (current_rgb, demo.states[t]),
                             previous_target, self.targets)
        if self.augment:
            # One transform per view, shared across the two observations.
            shape = (1, len(VIEWS), 1, 1, 1)
            gain = np.random.uniform(0.9, 1.1, size=shape).astype(np.float32)
            bias = np.random.uniform(-8, 8, size=shape).astype(np.float32)
            inputs["rgb"] = np.clip(inputs["rgb"] * gain + bias, 0, 255).astype(np.uint8)
        return inputs, self.targets.label(demo.actions[t])


class VideoBatches:
    """Shuffle within small groups of episodes so video decoding can be reused."""

    def __init__(self, dataset, batch_size, seed):
        self.offsets = dataset.episode_offsets
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        for group in torch.randperm(len(self.offsets) - 1, generator=self.generator).split(4):
            indices = torch.cat([torch.arange(self.offsets[i], self.offsets[i + 1]) for i in group])
            order = torch.randperm(len(indices), generator=self.generator)
            yield from (batch.tolist() for batch in indices[order].split(self.batch_size))
