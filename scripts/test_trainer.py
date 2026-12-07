"""Milestone 5: the trainer's recomputed log-probabilities match the engine's (check 1); backward speed and memory.

Usage: python scripts/test_trainer.py runs/engine-smoke
"""
import glob
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.trainer import Trainer  # noqa: E402

run = sys.argv[1] if len(sys.argv) > 1 else "runs/engine-smoke"
recs = [torch.load(f, weights_only=False) for f in sorted(glob.glob(f"{run}/*/rollout.pt"))]
trainer = Trainer("/data/models/Qwen3.5-0.8B", "cuda")
norm = sum(int(r["sampled"].sum()) for r in recs)
print(f"{len(recs)} episodes, {sum(len(r['ids']) for r in recs):,} tokens, {norm:,} sampled")

for i, rec in enumerate(recs):
    st = trainer.episode(rec, 1.0, norm, backward=False)
    d = (st["logp"].cpu() - rec["logp"]).abs()
    print(f"episode {i}: trainer vs engine |dlogp| mean {d.mean():.4f}  p99 {d.quantile(0.99):.4f}  max {d.max():.4f}"
          f"  entropy/token {st['entropy'] / max(1, st['sampled']):.3f}")

advs = [1.0, -1.0, 0.5, -0.5][:len(recs)]
for trial in range(2):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    tokens = 0
    for rec, a in zip(recs, advs):
        st = trainer.episode(rec, a, norm, backward=True)
        tokens += st["tokens"]
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gn = trainer.step()
    print(f"trial {trial}: forward+backward {tokens:,} tokens in {dt:.1f} s -> {tokens / dt:,.0f} tokens/s; "
          f"grad norm {gn:.4f}; peak memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
t0 = time.perf_counter()
path = trainer.export("/dev/shm/craftax_rl_test")
print(f"exported {path} in {time.perf_counter() - t0:.1f} s")
