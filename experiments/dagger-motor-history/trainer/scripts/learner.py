"""One actor, one GPU, fresh correction windows. Same two-pass sampler as round 82."""

import argparse
from collections import Counter
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from so101.data.multitask_windows import TASKS
from so101.trainer.replay_schedule import age_replay_plan, heavy_replay_plan, pass_boundary, rotated_schedule


def item(pool, i):
    return pool.paths[pool.file[i]], pool.rows[i]


def score_range(model, pools, start, stop):
    """Keep the same 20 examples per task and batch shapes on every GPU."""
    import torch

    from so101.trainer.multitask import prefetch

    def examples():
        for first in range(start, stop, 20):
            left, right, both = [
                [item(pool, i) for i in range(first, first + 20)] for pool in pools
            ]
            yield left + right, both

    rows = []
    device = next(model.parameters()).device
    with (
        torch.cuda.device(device),
        torch.inference_mode(),
        torch.autocast("cuda", dtype=torch.bfloat16),
    ):
        for pair in prefetch(examples(), device):
            errors = torch.cat([model.losses(part) for part in pair])
            rows.append((errors[:, 0] + 0.05 * errors[:, 1]).reshape(3, 20))
        return torch.cat(rows, dim=1).cpu().numpy()


def score_block(model, pools, helper=None):
    """Join disjoint score ranges in stable task order before sampling."""
    model.eval()
    if helper is None:
        return score_range(model, pools, 0, 800)
    # Each learner has a dedicated replica on the shared fourth GPU. Finish
    # the snapshot before dispatch. Keep BN buffers, dropout and RNG frozen.
    replica, split = helper
    replica.load_state_dict(model.state_dict())
    replica.eval()
    with ThreadPoolExecutor(1) as executor:
        last = executor.submit(score_range, replica, pools, split, 800)
        first = score_range(model, pools, 0, split)
        return np.concatenate((first, last.result()), axis=1)


def rescore(model, pools, rng, helper=None):
    """Read the full current block once in eval mode, with no BN or RNG updates."""
    error = score_block(model, pools, helper)
    if not np.isfinite(error).all():
        raise ValueError("Nonfinite sampling losses")
    for loss, pool in zip(error, pools, strict=True):
        weight = np.bincount(pool.order, minlength=800) * (
            0.5 + np.minimum(loss / max(loss.mean(), 1e-8), 3.0)
        )
        yield rng.choice(800, 800, p=weight / weight.sum())


def _indices(pool, rng):
    while True:
        yield from rng.permutation(pool.order)


def learn_block(model, opt, current, past, quota, seed, head_lr=1e-5, helper=None,
                *, offset=0, cursors=None, draw_log=None):
    from so101.trainer.multitask import train_steps

    rng = np.random.default_rng(seed)
    if [len(p.rows) for p in current] != [800] * 3 or quota[0] != 4800:
        raise ValueError("Incorrect task budget")
    schedule = list(rotated_schedule(quota, offset))
    # A caller can retain historical task iterators across the five blocks.
    history = [] if cursors is None else cursors
    if not history:
        history.extend([_indices(p, rng) for p in group] for group in past)
    order = [iter(rng.permutation(800)) for _ in current]
    priority = []
    progress = [0] * 3

    def batches(steps):
        for batch in steps:
            single, dual = [], []
            for source, task in batch:
                if source:
                    pool = past[source - 1][task]
                    index = next(history[source - 1][task])
                    kind = "history"
                else:
                    progress[task] += 1
                    queue = order if progress[task] <= 800 else priority
                    pool, index = current[task], next(queue[task])
                    kind = "guaranteed" if queue is order else "priority"
                sample = item(pool, index)
                if draw_log is not None:
                    draw_log.append((*pool.ids[index], task, kind))
                (dual if task == 2 else single).append(sample)
            yield single, dual

    # A 64-example batch can straddle the pass boundary. Score just before
    # that batch, keeping the last few guaranteed draws ahead of all repeats.
    split = pass_boundary(schedule)
    reports = []
    for i, steps in enumerate((schedule[:split], schedule[split:])):
        if i:
            t = time.monotonic()
            priority = [
                iter(indices) for indices in rescore(model, current, rng, helper)
            ]
            reports[0]["rescore_seconds"] = time.monotonic() - t
            reports[0]["gpu3_examples"] = 3 * (800 - helper[1]) if helper else 0
        reports.append(
            train_steps(
                [model],
                [opt],
                [],
                len(steps),
                [seed],
                0,
                len(steps),
                fixed_lr=head_lr,
                block_quotas=True,
                batch_stream=batches(steps),
            )
        )
    if progress != [1600] * 3:
        raise RuntimeError("Current coverage mismatch")
    return reports


