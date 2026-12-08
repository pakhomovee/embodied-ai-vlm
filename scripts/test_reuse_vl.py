"""Rollout reuse in StreamTrainer.block, on a small float32 model (first N layers) and the saved profile blocks.

    python scripts/test_reuse_vl.py [--layers 2] [--chunk-tokens 1024]

Checks, with the learning rate at 0 so all passes see the same weights:
1. a non-final pass (final=False) leaves every game's stream and carry unchanged;
2. its gradient equals the final pass's gradient, although it skips trailing pieces without loss;
3. reuse (non-final + final pass per step) gives the same gradient and the same carries as a single pass.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.trainer_vl import StreamTrainer  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="/data/models/Qwen3-VL-8B-Thinking")
ap.add_argument("--blocks", default="/data/cache/profile_blocks")
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--chunk-tokens", type=int, default=1024, help="small, so blocks split into several pieces")
args = ap.parse_args()

infos = [json.loads(f.read_text()) for f in sorted(Path(args.blocks).glob("*.json"))]
for i in infos:
    i["path"] = str(Path(args.blocks) / Path(i["path"]).name)
recs = {(i["gid"], i["block"]): torch.load(i["path"], weights_only=False) for i in infos}
steps = [sorted((i for i in infos if i["block"] == b), key=lambda i: i["gid"]) for b in sorted({i["block"] for i in infos})]
# Advantage patterns: none (skipped whole in a non-final pass), first round only (trailing pieces skipped), last round.
for s in steps:
    for j, i in enumerate(s):
        n = i["rounds"]
        i["adv"] = [[0.0] * n, [0.5] + [0.0] * (n - 1), [0.0] * (n - 1) + [-0.3]][j % 3]
norm = sum(int(r["sampled"].sum()) for r in recs.values())

tr = StreamTrainer(args.model, "cuda:0", lr=0.0, chunk_tokens=args.chunk_tokens, dtype=torch.float32,
                   num_layers=args.layers)


def grads():
    tr.offload.flush()
    torch.cuda.synchronize()
    out = [s.clone() for s in tr.sums]
    for s in tr.sums:
        s.zero_()
    return out


def add(total, g):
    return g if total is None else [a + b for a, b in zip(total, g)]


def snapshot(g):
    c = g.carry
    t = lambda xs: None if xs is None else [x.clone() for x in xs]
    return dict(ids=list(g.ids), rs=list(g.round_start), win=list(g.window), rounds=g.rounds_trained,
                carry=None if c is None else dict(k=t(c.win_k), v=t(c.win_v), sk=t(c.sys_k_raw), sv=t(c.sys_v),
                                                  idx=None if c.win_idx is None else c.win_idx.clone()))


def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if torch.is_tensor(a):
        return a.shape == b.shape and torch.equal(a, b)
    return a == b


def rel(a, b):
    num = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(x - y) for x, y in zip(a, b)]))
    den = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(x) for x in a]))
    return float(num / den.clamp(min=1e-30))


ok = True
# Single pass (the trainer before reuse).
for s in steps:
    for i in s:
        tr.block(recs[(i["gid"], i["block"])], i["adv"], norm)
g_single = grads()
c_single = {gid: snapshot(g) for gid, g in tr.games.items()}

# Reuse: per step a non-final pass, then the final pass.
tr.games = {}
g_first = g_final = None
skipped = sampled = seen = 0
for s in steps:
    for i in s:
        g = tr.games.get(i["gid"])
        before = None if g is None else (snapshot(g), g.carry, [x.data_ptr() for x in g.carry.win_k or []])
        st = tr.block(recs[(i["gid"], i["block"])], i["adv"], norm, final=False)
        after = tr.games.get(i["gid"])
        if before is None:
            ok &= after is None
        else:
            ok &= after is g and same(snapshot(after), before[0]) and after.carry is before[1]
            ok &= [x.data_ptr() for x in after.carry.win_k or []] == before[2]
        if any(i["adv"]):
            sampled += int(recs[(i["gid"], i["block"])]["sampled"].sum())
            seen += st["seen"]
        else:
            skipped += st["tokens"] == 0
    state_ok = ok
    g_first = add(g_first, grads())
    for i in s:
        tr.block(recs[(i["gid"], i["block"])], i["adv"], norm, final=True)
    g_final = add(g_final, grads())
c_reuse = {gid: snapshot(g) for gid, g in tr.games.items()}

r_pass = rel(g_final, g_first)
r_single = rel(g_single, g_final)
carry_ok = c_single.keys() == c_reuse.keys() and all(same(c_single[k], c_reuse[k]) for k in c_single)
print(f"{len(infos)} blocks in {len(steps)} steps; non-final pass: {skipped} zero-advantage blocks skipped, "
      f"{seen:,} of {sampled:,} sampled tokens processed in blocks with loss")
print(f"1. non-final pass left the games unchanged: {state_ok}")
print(f"2. gradient non-final vs final pass: relative difference {r_pass:.2e}")
print(f"3. gradient reuse (final passes) vs single pass: relative difference {r_single:.2e}; carries identical: {carry_ok}")
ok &= r_pass < 1e-5 and r_single < 1e-5 and carry_ok and seen < sampled
print("PASS" if ok else "FAIL")
