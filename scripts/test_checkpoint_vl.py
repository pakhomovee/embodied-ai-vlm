"""Round trip of StreamTrainer.save_checkpoint / load_checkpoint on a small model (first 2 layers).

    python scripts/test_checkpoint_vl.py
"""
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.trainer_vl import StreamTrainer  # noqa: E402

MODEL = "/data/models/Qwen3-VL-8B-Thinking"
a = StreamTrainer(MODEL, "cuda:0", num_layers=2)
for s in a.sums:
    s.normal_(0, 1e-3)
a.step()
with tempfile.TemporaryDirectory(dir="/data/cache") as d:
    a.save_checkpoint(d)
    a.join_checkpoint()
    b = StreamTrainer(MODEL, "cuda:0", num_layers=2)
    b.load_checkpoint(d)
ok = b.version == a.version
worst_m = max(float((x - y).abs().max()) for x, y in zip(a.master, b.master))
rel_v = max(float(((a.opt.state[x]["exp_avg_sq"] - b.opt.state[y]["exp_avg_sq"]).abs()
                   / a.opt.state[x]["exp_avg_sq"].abs().clamp(min=1e-30)).max()) for x, y in zip(a.master, b.master))
steps = {float(b.opt.state[y]["step"]) for y in b.master}
gpu = max(float((p.float() - q.float()).abs().max()) for p, q in zip(a.params, b.params))
print(f"version {a.version} -> {b.version}; master max |diff| {worst_m:.2e}; exp_avg_sq max relative diff {rel_v:.2e} "
      f"(bf16); optimizer steps {steps}; GPU weights max |diff| {gpu:.2e}")
ok &= worst_m == 0 and rel_v < 1e-2 and steps == {1.0} and gpu == 0
print("PASS" if ok else "FAIL")
