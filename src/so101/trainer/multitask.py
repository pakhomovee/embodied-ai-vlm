"""GPU-side inference history, balanced minibatches and overlapped host-to-device copies."""

import json
import math
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import numpy as np
import torch

from so101.data.domain import camera_effects, corrupt
from so101.data.multitask_windows import TASKS, window_dtype
from so101.expert.sampling import STRIDE


class BatchPolicy:
    """A private four-frame ring for every concurrent environment."""

    def __init__(self, model, *, graphs=True):
        self.model = model.eval()
        self.device = next(model.parameters()).device
        self.history = {}
        self.graphs = {}
        self.counts = {}
        self.cuda = self.device.type == "cuda"
        self.stream = torch.cuda.Stream(priority=-1) if self.cuda else None
        if self.cuda:
            self.stream.wait_stream(torch.cuda.current_stream())
            if graphs:
                with (
                    torch.cuda.stream(self.stream),
                    torch.inference_mode(),
                    torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False),
                ):
                    for arms in (1, 2):
                        for n in (1, 4):
                            args = (
                                torch.zeros(
                                    (n, arms + 1, 144, 192, 3),
                                    dtype=torch.uint8,
                                    device=self.device,
                                ),
                                torch.zeros((n, 4, arms, 7), device=self.device),
                                torch.zeros(n, dtype=torch.long, device=self.device),
                                torch.zeros(
                                    (n, 3, arms + 1, 108, 192),
                                    device=self.device,
                                    dtype=torch.bfloat16,
                                ),
                            )
                            for _ in range(3):
                                self._infer(*args)
                            graph = torch.cuda.CUDAGraph()
                            with torch.cuda.graph(graph, stream=self.stream):
                                outputs = self._infer(*args)
                            self.graphs[arms, n] = (graph, args, outputs)

    def _infer(self, rgb, states, task, old):
        current = self.model.images(rgb)
        features = torch.cat((old, current[:, None]), dim=1)
        return current, self.model.decode(features, states, task, aux=False)[
            :, :STRIDE
        ].contiguous()

    @torch.inference_mode()
    def __call__(self, requests):
        self.counts[len(requests)] = self.counts.get(len(requests), 0) + 1
        scope = torch.cuda.stream(self.stream) if self.cuda else nullcontext()
        with (
            scope,
            torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.cuda, cache_enabled=False
            ),
        ):
            return np.concatenate(
                [self._batch(requests[i : i + 4]) for i in range(0, len(requests), 4)]
            )

    def _batch(self, items):
        ids, tasks, steps, frames, state = zip(*items, strict=True)
        n = len(items)
        arms = len(state[0])
        rgb = torch.as_tensor(np.stack(frames), device=self.device)
        task = torch.as_tensor(tasks, device=self.device)
        for i, idx in enumerate(ids):
            if steps[i] == 0:
                self.history[idx] = (deque([state[i]] * 3, maxlen=3), deque(maxlen=3))
        old = [self.history[idx] for idx in ids]
        q = torch.as_tensor(
            np.array([[*s, x] for (s, _), x in zip(old, state, strict=True)]),
            device=self.device,
        )
        if 0 in steps:
            current = self.model.images(rgb)
            history = torch.stack(
                [
                    torch.stack([*prev, cur] if prev else [cur] * 4)
                    for (_, prev), cur in zip(old, current, strict=True)
                ]
            )
            out = self.model.decode(history, q, task, aux=False)[:, :STRIDE]
        else:
            previous = torch.stack([torch.stack(list(prev)) for _, prev in old])
            if self.graphs:
                graph, args, outputs = self.graphs[arms, 1 if n == 1 else 4]
                for dst, src in zip(args, (rgb, q, task, previous), strict=True):
                    dst[:n].copy_(src)
                graph.replay()
                current = outputs[0][:n].clone()
                out = outputs[1][:n]
            else:
                current, out = self._infer(rgb, q, task, previous)
        for (s, prev), x, cur in zip(old, state, current, strict=True):
            s.append(x)
            if not prev:
                prev.extend([cur] * 3)
            else:
                prev.append(cur)
        return out.cpu().numpy()


def _correction_counts(path, size):
    """One draw per window plus one each for failure and recovery."""
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as archive:
        outcome = json.loads(str(archive["row"]))["reason"]
        tags = archive["recovery"]
    if outcome not in ("success", "timeout", "fall") or tags.ndim != 2 or len(tags) != size:
        raise ValueError(f"Invalid DAgger sampling metadata for {path}")
    return 1 + int(outcome != "success") + (tags != "").any(axis=1)


class WindowPool:
    """Small indices stay in RAM. RGB comes from the four requested time offsets only."""

    def __init__(self, paths, *, prioritize_corrections=False, camera_seeds=None):
        self.camera_seeds = camera_seeds
        self.paths = [p.with_suffix(".rgb") for p in paths]
        arrays = [np.load(p, allow_pickle=False) for p in paths]
        self.rows = np.concatenate(arrays)
        self.file = np.repeat(np.arange(len(paths)), [len(a) for a in arrays])
        self.order = len(self.rows)
        if prioritize_corrections:
            counts = np.concatenate([
                _correction_counts(path, len(rows))
                for path, rows in zip(paths, arrays, strict=True)
            ])
            # Shuffle indices only. Keep one copy of the targets and RGB.
            self.order = np.repeat(np.arange(len(self.rows)), counts)

    def draw(self, rng):
        while True:
            for i in rng.permutation(self.order):
                j = self.file[i]
                item = (self.paths[j], self.rows[i])
                yield item if self.camera_seeds is None else (*item, self.camera_seeds[j])


def batches(sources, steps, seed):
    """Each source is separately task-balanced over each three consecutive steps."""
    rng = np.random.default_rng(seed)
    if sum(n for n, _ in sources) != 64:
        raise ValueError("Expected effective batch 64")
    draws = [(count, [pools[t].draw(rng) for t in TASKS]) for count, pools in sources]
    for step in range(steps):
        single, dual = [], []
        start = step % 3
        for count, pools in draws:
            for i in range(count):
                task = (start + i) % 3
                (dual if task == 2 else single).append(next(pools[task]))
            start = (start + count) % 3
        yield single, dual


def _load(group, arms, pinned):
    n = len(group)
    values = np.empty(n, window_dtype(arms))
    rgb = torch.empty(
        (n, 4, arms + 1, 144, 192, 3), dtype=torch.uint8, pin_memory=pinned
    )
    target = rgb.numpy()
    size = target[0, 0].nbytes
    for i, (path, row, *augmentation) in enumerate(group):
        seed = augmentation[0] if augmentation else None
        effects = camera_effects(seed, arms + 1) if seed is not None else None
        values[i] = row
        fd = os.open(path, os.O_RDONLY)
        try:
            for j, frame in enumerate(row["frame"]):
                if j and frame == row["frame"][j - 1]:
                    target[i, j] = target[i, j - 1]
                elif os.preadv(fd, [target[i, j]], int(frame) * size) != size:
                    raise OSError(f"Truncated RGB store {path}")
                elif effects:
                    target[i, j] = corrupt(target[i, j], effects, seed, frame)
        finally:
            os.close(fd)
    out = {"rgb": rgb}
    for k in values.dtype.names:
        if k != "frame":
            tensor = torch.from_numpy(values[k].copy())
            out[k] = tensor.pin_memory() if pinned else tensor
    return out


def prefetch(iterator, device, depth=3):
    """Parallel NVMe reads into pinned tensors and asynchronous double buffering."""
    cuda = device.type == "cuda"
    stream = torch.cuda.Stream() if cuda else None
    with ThreadPoolExecutor(max_workers=depth) as pool:

        def load(pair):
            return tuple(_load(group, i, cuda) for i, group in enumerate(pair, 1))

        pending = deque()

        def submit():
            item = next(iterator, None)
            if item is not None:
                pending.append(pool.submit(load, item))

        for _ in range(depth):
            submit()

        def next_batch():
            pair = pending.popleft().result()
            submit()
            if not cuda:
                return pair, None
            with torch.cuda.stream(stream):
                pair = tuple(
                    {k: x.to(device, non_blocking=True) for k, x in part.items()}
                    for part in pair
                )
                return pair, stream.record_event()

        if not pending:
            return
        batch, event = next_batch()
        while True:
            if cuda:
                here = torch.cuda.current_stream()
                here.wait_event(event)
                for part in batch:
                    for x in part.values():
                        x.record_stream(here)
            following = next_batch() if pending else None
            yield batch
            if following is None:
                break
            batch, event = following


def optimizer(model):
    backbone = list(model.backbone.parameters())
    head = [
        p for name, p in model.named_parameters() if not name.startswith("backbone.")
    ]
    return torch.optim.AdamW(
        [{"params": backbone, "lr": 3e-5}, {"params": head, "lr": 3e-4}],
        weight_decay=1e-4,
        fused=backbone[0].is_cuda,
    )


def learning_rate(step, total, bc):
    warmup = min(500, total // 10) if bc else 0
    peak, end = (3e-4, 5e-5) if bc else (5e-5, 1e-5)
    if step < warmup:
        return peak * (step + 1) / warmup
    return end + (peak - end) * 0.5 * (
        1 + math.cos(math.pi * (step - warmup) / max(total - warmup - 1, 1))
    )


def train_steps(
    model,
    opt,
    sources,
    count,
    seed,
    offset,
    total,
    *,
    bc=False,
    coefficients=(1.0, 0.05, 0.1, 0.05),
    progress=None,
    fixed_lr=None,
):
    model.train()
    device = next(model.parameters()).device
    weights = torch.tensor(coefficients, device=device)
    losses = torch.zeros_like(weights)
    t = time.monotonic()
    for i, pair in enumerate(prefetch(batches(sources, count, seed), device)):
        lr = fixed_lr if fixed_lr is not None else learning_rate(offset + i, total, bc)
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = lr * 0.1, lr
        opt.zero_grad(set_to_none=True)
        for part in pair:
            with torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                value = model.losses(part).sum(0) / 64
                loss = (value * weights).sum()
            loss.backward()
            losses += value.detach()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if progress and (i + 1) % 250 == 0:
            progress(i + 1, time.monotonic() - t, lr)
    summary = (losses / count).tolist()
    if not all(map(math.isfinite, summary)):
        raise ValueError("Nonfinite loss")
    return {
        "steps": count,
        "losses": summary,
        "lr": lr,
        "seconds": time.monotonic() - t,
    }
