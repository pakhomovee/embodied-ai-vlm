"""Peak trainer memory and speed on one (long) recorded episode. Usage: python scripts/test_trainer_memory.py RECORD"""
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.trainer import Trainer  # noqa: E402

rec = torch.load(sys.argv[1], weights_only=False)
trainer = Trainer("/data/models/Qwen3.5-0.8B", "cuda", chunk_tokens=12288)
print(f"{len(rec['ids']):,} tokens, {len(rec['forced'])} rounds, base memory {torch.cuda.memory_allocated() / 2**30:.1f} GB")
for trial in range(2):
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    st = trainer.episode(rec, 1.0, int(rec["sampled"].sum()))
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"trial {trial}: chunk {st['chunk_tokens']}, {st['tokens'] / dt:,.0f} tokens/s, "
          f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
