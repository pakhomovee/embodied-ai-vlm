"""Engine check for Qwen3-VL: sessions, eviction, system-key re-rotation, DeepStack, budget forcing and caps.

Plays two short scripted games through the engine with a small window (so rounds get evicted), then recomputes the
log-probability of every sampled token with a slow dense reference that implements the window semantics from scratch
(fp32 attention, explicit eviction, DeepStack on each round's image tokens).

    python scripts/test_engine_vl.py [--no-graphs] [--rounds 6] [--window 2]
"""
import argparse
import base64
import glob
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.engine import Engine  # noqa: E402
from craftax_rl.prompts import RULES, feedback, first_turn  # noqa: E402
from craftax_rl.qwen35.chunked import Carry, forward_chunk, plan_chunks, stream_from_record  # noqa: E402
from craftax_rl.qwen35.model import apply_rope  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="/data/models/Qwen3-VL-8B-Thinking")
p.add_argument("--frames", default="/data/craftax-rl/runs/qwen3vl8b-cap1024-g0/s0-r0/frames")
p.add_argument("--no-graphs", action="store_true")
p.add_argument("--rounds", type=int, default=6)
p.add_argument("--window", type=int, default=2)
p.add_argument("--window-tokens", type=int, help="also evict by tokens (engine window_tokens)")
p.add_argument("--kv-tokens", type=int, help="cap the KV pool (a small pool forces the games to swap)")
args = p.parse_args()
dev = "cuda"
torch.manual_seed(0)

t0 = time.time()
engine = Engine(args.model, dev, max_games=4, window_rounds=args.window, use_graphs=not args.no_graphs,
                kv_reserve_gb=6, window_tokens=args.window_tokens, max_round_tokens=400 if args.window_tokens else 1600,
                max_kv_tokens=args.kv_tokens, spare_blocks=4 if args.kv_tokens else 64)
engine.start()
print(f"engine up in {time.time() - t0:.0f} s: {engine.num_blocks * 64:,} KV tokens", flush=True)
chat, model = engine.chat, engine.model
frames = [Path(f).read_bytes() for f in sorted(glob.glob(f"{args.frames}/*.png"))]
url = lambda png: "data:image/png;base64," + base64.b64encode(png).decode()
games = {"A": dict(max_think=48, max_reply=20, temperature=1.0), "B": dict(max_think=160, max_reply=20, temperature=1.0)}
finishes = {g: [] for g in games}
t0 = time.time()
for t in range(args.rounds):
    text = first_turn() if t == 0 else feedback(t, "NOOP", True, "no visible effect", 0.0, [], 0)
    user = {"role": "user", "content": [{"type": "text", "text": text},
                                        {"type": "image_url", "image_url": {"url": url(frames[t])}}]}
    msgs = [{"role": "system", "content": RULES}, user] if t == 0 else [{"role": "assistant", "content": ""}, user]
    queues = {g: engine.submit(g, msgs, params) for g, params in games.items()}
    for g, q in queues.items():
        while True:
            kind, value = q.get()
            if kind == "done":
                finishes[g].append((value["finish_reason"], value["budget_forced"], value["usage"]["think_tokens"]))
                break
            if kind == "error":
                raise RuntimeError(value)
print(f"played {args.rounds} rounds x {len(games)} games in {time.time() - t0:.0f} s; "
      f"{engine.stats['generated']} tokens generated; swaps out {engine.stats['swaps']}, "
      f"in {engine.stats.get('swaps_in', 0)} ({engine.stats.get('t_swap', 0.0):.2f} s)", flush=True)
records = {g: engine.close_session(g, write=False) for g in games}
torch.save(records, "/data/cache/engine_vl_records.pt")  # reused by scripts/test_truncation_vl.py
print("turn endings (finish, budget_forced, thinking tokens):")
for g in games:
    print(f"  game {g}: {finishes[g]}")


def check_caps(g, rec):
    """Forced turns contain exactly one inserted </think>; every reply has at most max_reply sampled tokens."""
    ids, sampled = rec["ids"].tolist(), rec["sampled"].tolist()
    rs = rec["round_start"].tolist()
    ok = True
    for r in range(len(rs) - 1):
        seg = list(zip(ids[rs[r]:rs[r + 1]], sampled[rs[r]:rs[r + 1]]))
        if rec["forced"][r]:
            ok &= len([1 for i, s in seg if not s and i == chat.think_end]) == 1
        try:
            end = next(k for k, (i, s) in enumerate(seg) if i == chat.think_end)
        except StopIteration:
            continue
        ok &= len([s for i, s in seg[end + 1:] if s]) <= games[g]["max_reply"]
    return ok


for g, rec in records.items():
    print(f"game {g}: {len(rec['ids'])} tokens, {len(rec['forced'])} rounds, window {rec['window'].tolist()}, "
          f"delta {rec['delta'].tolist()}, forced {rec['forced'].tolist()}, caps ok: {check_caps(g, rec)}")


def logp_of(rec, hidden):
    idx = torch.nonzero(rec["sampled"]).squeeze(1).to(dev)
    tgt = rec["ids"].long().to(dev)[idx]
    logits = model.logits(hidden[idx - 1]).float()
    return torch.log_softmax(logits, -1).gather(1, tgt[:, None])[:, 0]


def reference_logp(rec):
    """Round by round with dense caches, explicit eviction, DeepStack and fp32 attention."""
    stream = stream_from_record(rec, chat, dev)
    assert torch.equal(stream.delta().cpu(), rec["delta"]), (stream.delta(), rec["delta"])
    rs, win, deltas = rec["round_start"].tolist(), rec["window"].tolist(), rec["delta"].tolist()
    s = rec["sys_len"]
    segs = [(0, s, None)] + [(rs[r], rs[r + 1], r) for r in range(len(rs) - 1)]
    sys_raw, sys_v, kept = {}, {}, {}
    out = []
    with torch.no_grad():
        for a, b, r in segs:
            ids = stream.ids[a:b]
            emb, ds = (None, None) if r is None else model.image_embeds(stream.pixels[r].to(dev),
                                                                        stream.grids[r].to(dev))
            img_idx = torch.nonzero(ids == model.config.image_token_id).squeeze(1)
            x = model.embed(ids, emb, model.config.image_token_id)
            cos, sin = model.rope(stream.pos[:, a:b])
            for li, layer in enumerate(model.layers):
                attn = layer.self_attn
                q, k, v, k_raw, gate = attn.project(layer.input_layernorm(x), cos, sin)
                n = b - a
                if r is None:
                    keys, vals = k, v
                    mask = torch.ones(n, n, dtype=torch.bool, device=dev).tril()
                    sys_raw[li], sys_v[li] = k_raw, v
                else:
                    scos, ssin = model.rope(stream.pos[:, :s] + deltas[r])
                    prev = [kv for rr, kv in kept.get(li, []) if win[r] <= rr < r]
                    keys = torch.cat([apply_rope(sys_raw[li], scos, ssin)] + [kv[0] for kv in prev] + [k])
                    vals = torch.cat([sys_v[li]] + [kv[1] for kv in prev] + [v])
                    m0 = keys.shape[0] - n
                    mask = torch.cat([torch.ones(n, m0, dtype=torch.bool, device=dev),
                                      torch.ones(n, n, dtype=torch.bool, device=dev).tril()], 1)
                    kept.setdefault(li, []).append((r, (k, v)))
                rep = attn.heads // attn.kv_heads
                kk = keys.float().repeat_interleave(rep, 1)
                vv = vals.float().repeat_interleave(rep, 1)
                sc = torch.einsum("qhd,khd->hqk", q.float(), kk) * attn.head_dim ** -0.5
                sc = sc.masked_fill(~mask[None], float("-inf"))
                o = torch.einsum("hqk,khd->qhd", torch.softmax(sc, -1), vv).to(x.dtype)
                x = layer.finish(x, attn.output(o, gate))
                x = model.deepstack_add(x, li, img_idx, ds)
            out.append(model.norm(x))
    return logp_of(rec, torch.cat(out))


def trainer_logp(rec, chunk_tokens, truncate=False):
    """The trainer's chunked forward (qwen35.chunked) with the carry between chunks."""
    stream = stream_from_record(rec, chat, dev)
    carry, hidden = Carry(), []
    with torch.no_grad():
        for ra, rb in plan_chunks(stream, chunk_tokens):
            pix = torch.cat([stream.pixels[r] for r in range(ra, rb)]).to(dev)
            grid = torch.cat([stream.grids[r] for r in range(ra, rb)]).to(dev)
            h, _ = forward_chunk(model, stream, carry, ra, rb, model.image_embeds(pix, grid), grad_ckpt=False,
                                 truncate_rounds=truncate)
            hidden.append(h)
    return logp_of(rec, torch.cat(hidden))


ok = all(check_caps(g, rec) for g, rec in records.items())
ok &= any(any(rec["forced"].tolist()) for rec in records.values())
if args.rounds > args.window or args.window_tokens:  # eviction expected
    ok &= any(len(set(rec["window"].tolist())) > 1 for rec in records.values())
for g, rec in records.items():
    eng, ref = rec["logp"].to(dev), reference_logp(rec)
    for name, other in (("slow reference", ref), ("trainer, 1 chunk", trainer_logp(rec, 10 ** 9)),
                        ("trainer, ~1 round/chunk", trainer_logp(rec, 1)),
                        ("trainer, 1 chunk, truncated", trainer_logp(rec, 10 ** 9, truncate=True))):
        d = (eng - other).abs()
        print(f"game {g}: engine vs {name:24s} |dlogp| mean {d.mean():.4f}  p99 {d.quantile(0.99):.4f}  "
              f"max {d.max():.4f}  ({len(d)} sampled tokens)", flush=True)
        ok &= float(d.mean()) < 0.05
print("PASS" if ok else "FAIL", flush=True)
