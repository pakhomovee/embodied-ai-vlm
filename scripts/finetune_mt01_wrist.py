"""Parameter-efficient wrist adaptation for frozen MT-01. Paired simulated frames only."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

if __package__:
    from .check_mt01_stack_inputs import FILES, load_model
    from .mt01_wrist_rollout import MODEL
else:
    from check_mt01_stack_inputs import FILES, load_model
    from mt01_wrist_rollout import MODEL


class WristAdapter(nn.Module):
    """Learn a spatial remapping and a residual correction on the wrist feature map only."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(192)
        self.compress = nn.Linear(192, 48)
        self.context = nn.Sequential(
            nn.Conv2d(48, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 48, 3, padding=1), nn.GELU()
        )
        self.mapping = nn.Linear(108, 108, bias=False)
        self.correct = nn.Linear(48, 192)
        self.bias = nn.Parameter(torch.zeros(108, 192))
        self.jaw = nn.Linear(1, 108 * 16)
        self.jaw_out = nn.Linear(16, 192, bias=False)
        with torch.no_grad():
            self.mapping.weight.copy_(torch.eye(108))
            self.correct.weight.zero_()
            self.correct.bias.zero_()
            self.jaw_out.weight.zero_()

    def forward(self, features, opening):
        x = features.reshape(-1, 108, 192)
        channels = self.compress(self.norm(x)).transpose(1, 2).reshape(-1, 48, 9, 12)
        detail = self.context(channels).flatten(2).transpose(1, 2)
        grip = self.jaw_out(self.jaw((opening.reshape(-1, 1) - 30) / 15).reshape(-1, 108, 16))
        y = self.mapping(x.transpose(1, 2)).transpose(1, 2)
        return (y + self.bias + self.correct(detail) + grip).reshape_as(features)


class Adapted(nn.Module):
    def __init__(self, base, adapter):
        super().__init__()
        self.base = base
        self.adapter = adapter

    def forward(self, rgb, states, task):
        if rgb.shape[2] != 2 or states.shape[2] != 1:
            raise ValueError("This wrist adapter supports only single-arm Lift and Stack")
        features = self.base.images(rgb)
        wrist = self.adapter(features[:, :, 1], states[:, :, 0, 5])
        return self.base.decode(torch.stack([features[:, :, 0], wrist], dim=2), states, task)


def adapted(model, path):
    adapter = WristAdapter()
    adapter.load_state_dict(load_file(str(path)), strict=True)
    return Adapted(model, adapter).eval()


def episode_files(pairs, corrections, valid_from):
    """Keep student corrections out of the validation split."""
    paths = sorted(pairs.glob("*.npz"))
    if corrections:
        primary = json.loads((pairs / "run.json").read_text())
        extra = json.loads((corrections / "run.json").read_text())
        if not extra.get("correct") or primary["camera_fit"] != extra["camera_fit"]:
            raise ValueError("Expected teacher corrections for the same camera")
        added = sorted(corrections.glob("*.npz"))
        if not added or any(int(p.stem.split("-")[1]) >= valid_from for p in added):
            raise ValueError("Require correction trajectories outside the validation seeds")
        paths.extend(added)
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Duplicate task and seed")
    return paths


def follow_collection(pairs, corrections, valid_from):
    """Only read an episode after the writer has closed it and logged its result."""
    roots = [pairs] + ([corrections] if corrections else [])
    configs = {root: json.loads((root / "run.json").read_text()) for root in roots}
    expected = {root: cfg["count"] * len(cfg["tasks"]) for root, cfg in configs.items()}
    seen = set()
    last_progress = time.monotonic()
    while True:
        done = True
        for root in roots:
            log = root / "results.jsonl"
            lines = log.read_text().splitlines(keepends=True) if log.exists() else []
            rows = [json.loads(s) for s in lines if s.endswith("\n")]
            done &= len(rows) == expected[root]
            for r in rows:
                path = root / f"{r['task']}-{r['seed']}.npz"
                if path in seen or (
                    root == pairs and r["reason"] != "success" and not configs[root].get("include_attempts")
                ):
                    continue
                yield path
                seen.add(path)
                last_progress = time.monotonic()
        if done:
            if seen != set(episode_files(pairs, corrections, valid_from)):
                raise ValueError("Logged episodes and paired files differ")
            break
        if time.monotonic() - last_progress > 180:
            raise RuntimeError("No new training episodes for three minutes. Check the collection log.")
        time.sleep(1)


@torch.no_grad()
def encode(model, pairs, view, valid_from, corrections=None, follow=False):
    stacks = []
    names = []
    splits = {"train": [], "validation": []}
    files = follow_collection if follow else episode_files
    for path in files(pairs, corrections, valid_from):
        task, seed = path.stem.split("-")
        subset = "validation" if int(seed) >= valid_from else "train"
        with np.load(path, allow_pickle=False) as data:
            # One record per replan. Histories are clamped to this episode's own frame zero.
            rgb = torch.from_numpy(np.stack([data[k] for k in ("front", "wrist", view)], axis=1))
            tokens = torch.cat([model.images(batch) for batch in rgb.split(8)])
            states = torch.from_numpy(data["state"])
            predictions = torch.from_numpy(data["teacher"])
        splits[subset].append(path.stem)
        names.append((path.parent != pairs, path.stem))
        stacks.append((tokens, states, predictions, int(task == "stack"), subset))
    if not all(splits.values()):
        raise ValueError("Need both training and validation episodes")
    # Match the order of an offline rerun, independent of in-flight collection.
    ordered = sorted(zip(names, stacks), key=lambda x: x[0])
    stacks = [v for _, v in ordered]
    lengths = [len(t) for t, *_ in stacks]
    histories = []
    for offset, length in zip(np.cumsum([0] + lengths[:-1]), lengths, strict=True):
        histories.append(int(offset) + (torch.arange(length)[:, None] + torch.arange(-3, 1)).clamp_min(0))
    data = {
        "x": torch.cat([s[0] for s in stacks]),
        "q": torch.cat([s[1] for s in stacks]),
        "target": torch.cat([s[2] for s in stacks]),
        "history": torch.cat(histories),
        "task": torch.cat([torch.full((len(s[0]),), s[3]) for s in stacks]),
        "val": torch.cat([torch.full((len(s[0]),), s[4] == "validation") for s in stacks]),
    }
    return data, splits


def decode(model, adapter, data, idx, role="student"):
    h = data["history"][idx]
    q = data["q"][h]
    x = data["x"][h]
    wrist = x[:, :, 1] if role == "teacher" else x[:, :, 2]
    if role == "student":
        wrist = adapter(wrist, q[:, :, 5])
    return model.decode(
        torch.stack([x[:, :, 0], wrist], dim=2), q[:, :, None], data["task"][idx], aux=False
    )[:, :, 0]


def errors(pred, teacher):
    delta = (pred[:, :5, :5] - teacher[:, :5, :5]).abs().mean((1, 2))
    grip = ((pred[:, :5, 5] > 0) != (teacher[:, :5, 5] > 0)).float().mean(1)
    return delta, grip


@torch.no_grad()
def validate(model, adapter, data, indices, role):
    pred = torch.cat([decode(model, adapter, data, b, role) for b in indices.split(12)])
    delta, grip = errors(pred, data["target"][indices])
    result = {}
    for task, name in enumerate(("lift", "stack")):
        mask = data["task"][indices] == task
        if not mask.any():
            raise ValueError("Each split needs both tasks")
        result[name] = {
            "replans": int(mask.sum()),
            "angle_mae_deg": float(delta[mask].mean()),
            "intent_mismatch": float(grip[mask].mean()),
        }
    return result


def train(args):
    torch.manual_seed(19)
    torch.set_num_threads(3)
    model = load_model(args.model).requires_grad_(False)
    adapter = WristAdapter()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.init:
        adapter.load_state_dict(load_file(str(args.init)), strict=True)
    data, splits = encode(model, args.pairs, args.view, args.valid_from, args.corrections, args.follow)
    valid = torch.where(data["val"])[0]
    train = torch.where(~data["val"])[0]
    reference = validate(model, adapter, data, valid, "teacher")
    if max(m["angle_mae_deg"] for m in reference.values()) > 0.003:
        raise RuntimeError(f"Cached teacher prediction mismatch {reference}")
    base = validate(model, adapter, data, valid, "baseline")
    print("Replans", len(train), len(valid), "baseline", base, flush=True)
    metadata = {
        "episodes": splits,
        "model": FILES,
        "view": args.view,
        "baseline": base,
        "reference": reference,
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "init_sha256": hashlib.sha256(args.init.read_bytes()).hexdigest() if args.init else None,
        "camera_fit": json.loads((args.pairs / "run.json").read_text())["camera_fit"],
        "seed": 19,
        "steps": args.steps,
        "warmup": args.warmup,
        "train_windows": len(train),
        "validation_windows": len(valid),
        "metrics": [],
    }
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS unavailable")
    device = torch.device(args.device)
    model.to(device)
    adapter.to(device)
    data = {k: v.to(device) for k, v in data.items()}
    train = train.to(device)
    valid = valid.to(device)
    optimizer = torch.optim.AdamW(
        adapter.parameters(), lr=0.0006 if args.init else 0.002, weight_decay=0.002
    )
    best = float("inf")
    start = time.monotonic()
    weights = model.weights / model.weights.sum()
    for step in range(1, args.steps + 1):
        warmup = step <= args.warmup
        if step == args.warmup + 1:
            optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.00045, weight_decay=0.002)
        idx = train[torch.randint(len(train), (48 if warmup else 8,), device=device)]
        f = data["x"][idx]
        mapped = adapter(f[:, 2], data["q"][idx, 5])
        feature = F.smooth_l1_loss(mapped, f[:, 1], beta=0.25)
        loss = feature
        if not warmup:
            pred = decode(model, adapter, data, idx)
            teacher = data["target"][idx]
            arm = F.smooth_l1_loss(pred[:, :, :5], teacher[:, :, :5], beta=1.0, reduction="none").mean(2)
            grip = F.binary_cross_entropy_with_logits(
                pred[:, :, 5], torch.sigmoid(teacher[:, :, 5]), reduction="none"
            )
            loss = 0.3 * feature + ((arm + grip * 2) * weights).sum(1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(adapter.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if step in (args.warmup, args.steps) or (not warmup and step % 50 == 0):
            metrics = validate(model, adapter, data, valid, "student")
            score = sum(m["angle_mae_deg"] + 5 * m["intent_mismatch"] for m in metrics.values())
            metadata["metrics"].append({"step": step, "score": score, "validation": metrics})
            print(step, round(time.monotonic() - start, 1), metrics, flush=True)
            if score < best:
                best = score
                metadata.update(best_step=step, best=metrics)
                save_file(
                    {k: v.detach().cpu().contiguous() for k, v in adapter.state_dict().items()},
                    str(args.out / "adapter.safetensors"),
                    metadata={"view": args.view, "model": FILES["model.safetensors"]},
                )
            (args.out / "metrics.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--pairs", type=Path, required=True)
    p.add_argument("--corrections", type=Path)
    p.add_argument("--follow", action="store_true", help="Start encoding while the paired collection runs")
    p.add_argument("--init", type=Path, help="Optional prior wrist adapter, never a full MT-01 model")
    p.add_argument("--view", choices=["bracket", "alternate", "fitted"], default="bracket")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--valid-from", type=int, required=True, help="Hold out entire seeds >= this value for both tasks"
    )
    p.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--warmup", type=int, default=200)
    args = p.parse_args()
    if not 0 < args.warmup < args.steps:
        p.error("Choose 0 < warmup < steps")
    train(args)
