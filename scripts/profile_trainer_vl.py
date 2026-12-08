"""Where does a streaming-trainer step spend its time? Replays saved blocks through StreamTrainer.

    python scripts/profile_trainer_vl.py [--blocks /data/cache/profile_blocks] [--passes 3] [--step]

Each pass forgets the games and trains every block again in the trainer's order (all first blocks, then all second
blocks, ...). Pass 1 includes compilation; later passes show the steady state. Prints per-phase times, the gradient
offload's waits, and throughput; --step also times one optimizer step and one weight export.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.trainer_vl import StreamTrainer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/data/models/Qwen3-VL-8B-Thinking")
ap.add_argument("--blocks", default="/data/cache/profile_blocks")
ap.add_argument("--passes", type=int, default=3)
ap.add_argument("--step", action="store_true")
ap.add_argument("--forward-only", action="store_true", help="zero advantages: no backward")
ap.add_argument("--chunk-tokens", type=int, default=8192, help="trainer piece size (small values force splitting)")
ap.add_argument("--fp32-layers", type=int, help="exact check: first N decoder layers in float32")
args = ap.parse_args()

infos = [json.loads(f.read_text()) for f in sorted(Path(args.blocks).glob("*.json"))]
for i in infos:
    i["path"] = str(Path(args.blocks) / Path(i["path"]).name)
infos.sort(key=lambda i: (i["block"], i["gid"]))
recs = {(i["gid"], i["block"]): torch.load(i["path"], weights_only=False) for i in infos}
norm = sum(int(r["sampled"].sum()) for r in recs.values())

t0 = time.time()
small = dict(dtype=torch.float32, num_layers=args.fp32_layers) if args.fp32_layers else {}
tr = StreamTrainer(args.model, "cuda:0", chunk_tokens=args.chunk_tokens, **small)
print(f"trainer up in {time.time() - t0:.0f} s; {len(infos)} blocks, {norm:,} sampled tokens", flush=True)
tr.profile = True
for p in range(args.passes):
    tr.games, tr.times = {}, {}
    tr.offload.times.update(hook_wait=0.0, cpu_add=0.0, bytes=0)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    tokens = trained = 0
    loss = 0.0
    for s in tr.sums:
        s.zero_()
    for i in infos:
        adv = [0.0] * i["rounds"] if args.forward_only else i["rewards"]
        st = tr.block(recs[(i["gid"], i["block"])], adv, norm)
        tokens += st["tokens"]
        trained += st["trained"]
        loss += st["loss"]
    t1 = time.perf_counter()
    tr.offload.flush()
    t2 = time.perf_counter()
    gnorm = float(torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(s) for s in tr.sums])))
    print(f"   loss {loss:.6f}, gradient norm {gnorm:.6f}", flush=True)
    wall = t2 - t0
    ot = tr.offload.times
    print(f"pass {p + 1}: {tokens:,} tokens ({trained:,} with loss) in {wall:.1f} s = {tokens / wall:,.0f} tok/s; "
          f"flush after the last block {t2 - t1:.1f} s", flush=True)
    print("   phases: " + ", ".join(f"{k} {v:.1f} s" for k, v in tr.times.items()), flush=True)
    print(f"   offload: hooks waited {ot['hook_wait']:.1f} s, CPU adds {ot['cpu_add']:.1f} s for "
          f"{ot['bytes'] / 2 ** 30:.1f} GiB", flush=True)
if args.step:
    t0 = time.perf_counter()
    gn = tr.step()
    t1 = time.perf_counter()
    tr.export("/dev/shm/craftax_rl/profile")
    t2 = time.perf_counter()
    print(f"optimizer step {t1 - t0:.1f} s (grad norm {gn:.3f}), export {t2 - t1:.1f} s", flush=True)
print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB", flush=True)
