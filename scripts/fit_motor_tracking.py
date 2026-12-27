"""Fit the causal motor model on the 200 training demonstrations.

Run from the project root with the TA parquet files installed. This fits
simulated actuators only. No policy, image, reward or hardware access.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from scripts import replay_ta_fixed as replay
from so101.actuator.ta import demo_degrees
from so101.simulator.motor_response import _Response
from so101.simulator.motor_tracking import TrackingHistory

STEPS = 3200
SEEDS = (183, 316)
SPLIT = replay.ROOT / "experiments/records/motor-tracking-split.json"


def sequence(commands, measured, side):
    """Produce exactly the inputs available before each 30 Hz transition."""
    initial = measured[:1].copy()
    memory = TrackingHistory(initial)
    history = np.repeat(initial[:, None], 9, axis=1)
    label = np.eye(3)[[side]]
    x, y = [], []
    for action, target in zip(commands[:-1], measured[1:], strict=True):
        history[:, :-1] = history[:, 1:].copy()
        history[:, -1] = action
        features, _ = memory.advance(history, label)
        x.append(features[0])
        y.append(target[:5] - history[0, -4, :5])
    return np.clip(x, -6, 6), np.stack(y), np.ones((len(x), 1))


def training_data():
    split = json.loads(SPLIT.read_text())
    records = []
    for task, count in (("lift", 40), ("stack", 80), ("sort", 80)):
        groups = split[task]
        ids = groups["train"]
        reserved = {e for group in ("val", "test", "excluded") for e in groups[group]}
        if len(set(ids)) != count or len(ids) != count or not reserved.isdisjoint(ids):
            raise ValueError(f"Invalid training split for {task}")
        data = replay.archive(task)
        station = replay.replay_env(task, None, "station_8490", wrist_fit=True)
        try:
            scale = demo_degrees(np.ones(6 * len(station.arms)), station.station.arm)
        finally:
            station.close()
        for ep in ids:
            mask = data["episode_index"] == ep
            if mask.sum() < 2 or not np.array_equal(
                data["frame_index"][mask], np.arange(mask.sum())
            ):
                raise ValueError(f"Missing or incomplete training episode {task} {ep}")
            action = np.stack(data["action"][mask]) * scale
            measured = np.stack(data["observation.state"][mask]) * scale
            for arm in range(len(scale) // 6):
                slot = slice(arm * 6, arm * 6 + 6)
                side = 0 if len(scale) == 6 else arm + 1
                records.append(sequence(action[:, slot], measured[:, slot], side))
    return tuple(
        pad_sequence(
            [torch.tensor(x, dtype=torch.float32) for x in column], batch_first=True
        )
        for column in zip(*records, strict=True)
    )


def fit(data, seed):
    torch.manual_seed(seed)
    x, y, mask = data
    model = _Response(90).to(x.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, fused=x.is_cuda)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=0.004, total_steps=STEPS, pct_start=0.09
    )
    for step in range(STEPS):
        ids = torch.randint(len(x), (40,), device=x.device)
        prediction, _ = model(x[ids], None)
        error = prediction - y[ids]
        w = mask[ids]
        position = (error.square() + 0.10**2).sqrt().mean(-1, keepdim=True)
        loss = position.mul(w).sum() / w.sum()
        change = error[:, 1:] - error[:, :-1]
        motion = (change.square() + 0.07**2).sqrt().mean(-1, keepdim=True)
        loss = loss + 0.42 * (motion * w[:, 1:]).sum() / w.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        schedule.step()
        if (step + 1) % 800 == 0:
            print(f"member {seed} step {step + 1} loss {loss.item():.5f}", flush=True)
    return {k: v.cpu().numpy() for k, v in model.state_dict().items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda"),
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".npz":
        parser.error("Supply an unused .npz output path")
    torch.set_float32_matmul_precision("high")
    data = tuple(x.to(args.device) for x in training_data())
    print(
        "training arms",
        len(data[0]),
        "intervals",
        int(data[2].sum().item()),
        flush=True,
    )
    params = {}
    for i, seed in enumerate(SEEDS):
        params.update({f"{i}.{name}": value for name, value in fit(data, seed).items()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as dest:
        np.savez(dest, **params)
    print(args.output)


if __name__ == "__main__":
    main()
