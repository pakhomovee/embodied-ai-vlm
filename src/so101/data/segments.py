"""Offline-only training segments. Timed cut points are tied to the pinned BC release."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .demonstrations import Demonstration, phase_weights
from so101.evaluation.placement import RELAXED_TOLERANCE_M as TOLERANCE

RAW_CHECKSUM = "d6a8b8ce89c97048f128c0ad9619fd4f1640941bcde6135b98fdf199c6894951"
CONTEXT = 5
RESET_SHIFTS = (0, 5, 10, 15)
VARIANTS = ("D5", "D6", "D7")
CUTS = Path(__file__).resolve().parents[3] / "experiments/records/stack-segments.csv"


def cuts():
    with CUTS.open() as f:
        return {r["parent"]: r for r in csv.DictReader(f)}


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def placement_schedule(demos, attempts, entries):
    """Retain D1's acquisition and draw budget, but stop both starts and future labels."""
    records = cuts()
    starts, targets = [], []
    for demo, labels in zip(demos, attempts, strict=True):
        name = demo.directory.name
        row = records[name]
        n = len(demo.actions)
        stop = int(row["timed_first_placement_stop_exclusive"])
        offset = float(row["timed_first_max_offset_mm"])
        event = labels.summary["event_frame"]
        if (row["split"] != "train" or int(row["timed_input_frames"]) != n
                or not event + 15 < stop <= n or not 0 <= offset <= TOLERANCE * 1000
                or (stop < n and row["timed_held_1s"] != "True")):
            raise ValueError(f"{name}: invalid first-placement evidence")
        # A stable off-center stack is terminal for this experiment. Keep any
        # useful realignments leading to it, and remove later failed/retry labels.
        phases = labels.phases[:stop].copy()
        if stop < n:
            phases[max(event+1, stop-30):] = "release"
        weight = np.zeros(n, dtype=np.float64)
        weight[:stop] = .5 + .5 * phase_weights(phases)
        starts.append(weight)
        targets.append((np.arange(n) < stop).astype(np.float32))
        entries[name].update(used_steps=stop, placement_stop_exclusive=stop,
                             placement_offset_mm=offset, removed_steps=n-stop)
    return torch.as_tensor(np.concatenate(starts)), targets


def load_extra(path, targets, size, train, validation):
    """Read only verified training parents. Keep the regenerated context out of supervision."""
    path = path.resolve()
    data = json.loads(path.read_text())
    if data["version"] != 1 or data["archive_sha256"] != RAW_CHECKSUM or tuple(data["size"]) != size:
        raise ValueError("Incompatible segment archive or image resolution")
    records = cuts()
    parents = {d.directory.name: d.seed for d in train}
    heldout = {d.seed for d in validation}
    seen, demos = set(), []
    for r in data["candidates"]:
        name, seed, start = r["parent"], r["seed"], r["start"]
        row = records[name]
        outside = row["split"] == "outside" and row["outcome"] == "timeout"
        if (seed in heldout or (name, bool(start)) in seen or
                not (outside or (row["split"] == "train" and parents.get(name) == seed))):
            raise ValueError("Duplicate or held-out segment parent")
        seen.add((name, bool(start)))
        if "rejected" in r:
            continue
        file = path.parent / r["file"]
        video = file.with_suffix(".npy")
        context, n = r["context"], r["steps"]
        expected = "secondary" if start else "timeout"
        if (file.resolve().parent != path.parent or file_hash(file) != r["sha256"]
                or video.resolve().parent != path.parent or file_hash(video) != r["rgb_sha256"]
                or r["source"] != expected or (not start and not outside)
                or (start and start - int(row["second_candidate_start"]) not in RESET_SHIFTS)
                or context != (CONTEXT if start else 0)
                or not context * 8 < r["pickup_tick"] <= n * 8
                or not 0 <= r["max_offset_mm"] <= TOLERANCE * 1000):
            raise ValueError(f"Unverified segment {name}")
        with np.load(file) as arrays:
            states, actions, previous = (arrays[k] for k in ("states", "actions", "initial"))
            rgb = np.load(video, mmap_mode="r")
            if (states.shape != (n, 6) or actions.shape != states.shape or not np.isfinite(states).all()
                    or rgb.shape != (n, 2, 3, size[1], size[0]) or rgb.dtype != np.uint8
                    or (not start and not np.array_equal(previous, states[0]))):
                raise ValueError(f"Misaligned segment {name}")
            for action in actions:
                if not np.array_equal(targets.command(targets.label(action), previous), action):
                    raise ValueError(f"Unrepresentable command in {name}")
                previous = action
        meta = dict(task="stack", source=expected, parent_episode=name, reset=dict(seed=seed),
                    expert_start=context, first_pickup_tick=r["pickup_tick"], criterion="relaxed_stack")
        demos.append(Demonstration(file.with_suffix(""), meta, states, actions, r["sha256"], cached_video=(video, 0)))
    if not demos:
        raise ValueError("D6 requires verified training additions")
    return demos, data


class SegmentBatches:
    """Replace a length-proportional share of starts without changing D1's update schedule."""
    def __init__(self, base, weights, extra, seed):
        self.base, self.generator = base, base.generator
        self.base.weights = weights
        self.seed, self.epoch = seed, 1
        self.begin = base.offsets[-1]
        self.extra = extra
        self.available = int(torch.count_nonzero(weights)) + extra

    def __iter__(self):
        rng = torch.Generator().manual_seed(self.seed + 3000000 + self.epoch)
        total = added = 0
        self.samples = dict(sim_starts=0, optimizer_steps=0, segment_starts=0)
        for batch in self.base:
            total += len(batch)
            count = total * self.extra // self.available - added
            if count:
                ids = torch.randint(self.begin, self.begin+self.extra, (count,), generator=rng)
                for pos, index in zip(torch.randperm(len(batch), generator=rng)[:count], ids, strict=True):
                    batch[int(pos)] = int(index)
                added += count
            self.samples.update(sim_starts=total, segment_starts=added)
            self.samples["optimizer_steps"] += 1
            yield batch
