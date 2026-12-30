"""Directly addressable RGB frames and compact, aligned training windows."""

from pathlib import Path

import numpy as np

from so101.data.read_expert_bc import load_episode

TASKS = ("lift", "stack", "sort")
HISTORY = np.array([-15, -10, -5, 0])


def window_dtype(arms):
    return np.dtype(
        [
            ("frame", "i4", (4,)),
            ("states", "f4", (4, arms, 7)),
            ("motor", "f4", (arms, 16, 11)),
            ("bias", "f4", (arms, 5)),
            ("delay", "i8"),
            ("gain", "f4", (arms,5)),
            ("cal_offset", "f4", (arms,5)),
            ("previous", "f4", (arms,5)),
            ("limits", "f4", (arms,5,2)),
            ("task", "i8"),
            ("target", "f4", (30, arms, 6)),
            ("mask", "?", (30,)),
            ("xy", "f4", (arms + 1, 2, 2)),
            ("visible", "?", (arms + 1, 2)),
            ("grasp", "f4", (arms, 2)),
            ("object_mask", "?", (2,)),
        ]
    )


def make_windows(task, frame, states, arm, close, mask, xy, visible, grasp):
    n, _, arms, _ = states.shape
    rows = np.zeros(n, window_dtype(arms))
    rows["task"] = TASKS.index(task)
    rows["frame"] = frame
    rows["states"] = states
    rows["target"][..., :5] = arm
    rows["target"][..., 5] = close
    rows["mask"] = mask
    objects = grasp.shape[-1]
    rows["xy"][:, :, :objects] = xy
    rows["visible"][:, :, :objects] = visible
    rows["grasp"][:, :, :objects] = grasp
    rows["object_mask"][:, :objects] = True
    return rows


def save_windows(path, rows, frames):
    # Publish the index last. A crash before that leaves no usable partial episode.
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    raw = path.with_suffix(".rgb")
    tmp = path.with_suffix(".tmp")
    frames = np.ascontiguousarray(frames.transpose(0, 1, 3, 4, 2))
    if frames.dtype != np.uint8 or frames.shape[1:] != (
        rows["states"].shape[2] + 1,
        144,
        192,
        3,
    ):
        raise ValueError("Unexpected camera layout")
    if (
        rows["frame"].min() < 0
        or rows["frame"].max() >= len(frames)
        or not rows["mask"][:, 0].all()
    ):
        raise ValueError("Invalid history or empty target chunk")
    with tmp.open("wb") as f:
        frames.tofile(f)
    tmp.replace(raw)
    with tmp.open("wb") as f:
        np.save(f, rows, allow_pickle=False)
    tmp.replace(path)


def prepare_bc(pair):
    source, path = pair
    if path.exists() and path.with_suffix(".rgb").exists():
        return path
    row, d = load_episode(source)
    if (
        row["reason"] != "success"
        or row["split"] != "train"
        or not row["binary_gripper"]
    ):
        raise ValueError(f"Invalid demonstration {source}")
    t = np.arange(row["steps"])[:, None]
    hist = np.maximum(0, t + HISTORY)
    future = t + np.arange(30)
    valid = future < len(t)
    future = future.clip(max=len(t) - 1)
    states = np.concatenate((d["states"], d["previous_close"][..., None]), -1)
    windows = make_windows(
        row["task"],
        hist,
        states[hist],
        d["actions"][future, ..., :5],
        d["close_intents"][future],
        valid,
        d["xy"],
        d["visible"],
        d["grasp"],
    )
    save_windows(path, windows, d["rgb"])
    return path
