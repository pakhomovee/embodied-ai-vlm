"""Where does a trainer step spend GPU time? Profiles forward+backward over recorded episodes.

Usage: python scripts/profile_trainer.py runs/<run>
"""
import glob
import sys
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.trainer import Trainer  # noqa: E402

recs = [torch.load(f, weights_only=False) for f in sorted(glob.glob(f"{sys.argv[1]}/*/rollout.pt"))]
trainer = Trainer("/data/models/Qwen3.5-0.8B", "cuda")
norm = sum(int(r["sampled"].sum()) for r in recs)
tokens = sum(len(r["ids"]) for r in recs)
print(f"{len(recs)} episodes, {tokens:,} tokens, {norm:,} sampled ({norm / tokens:.0%})")
for rec in recs[:2]:
    trainer.episode(rec, 1.0, norm)  # compile / autotune
torch.cuda.synchronize()
t0 = time.perf_counter()
for rec in recs:
    trainer.episode(rec, 1.0, norm)
torch.cuda.synchronize()
dt = time.perf_counter() - t0
print(f"forward+backward: {tokens / dt:,.0f} tokens/s")
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    for rec in recs[:3]:
        trainer.episode(rec, 1.0, norm)
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=30, max_name_column_width=70))
