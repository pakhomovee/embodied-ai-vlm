"""Milestone 2: engine sessions, eviction, re-rotation, budget forcing and caps.

Plays two short scripted games through the engine with a 2-round window (so rounds get evicted), then recomputes the
log-probability of every sampled token with (a) the trainer's chunked forward and (b) a slow dense reference that
implements the window semantics from scratch. Usage: python scripts/test_engine.py [--no-graphs]
"""
import argparse
import base64
import glob
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.engine import Engine  # noqa: E402
from craftax_rl.prompts import RULES, feedback, first_turn  # noqa: E402
from craftax_rl.qwen35.chunked import Carry, forward_chunk, plan_chunks, stream_from_record  # noqa: E402
from craftax_rl.qwen35.model import apply_rope  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="/data/models/Qwen3.5-0.8B")
p.add_argument("--no-graphs", action="store_true")
p.add_argument("--rounds", type=int, default=6)
p.add_argument("--window", type=int, default=2)
args = p.parse_args()
dev = "cuda"
torch.manual_seed(0)

engine = Engine(args.model, dev, max_games=4, window_rounds=args.window, use_graphs=not args.no_graphs,
                kv_reserve_gb=12)
engine.start()
chat, model = engine.chat, engine.model
frames = [Path(f).read_bytes() for f in sorted(glob.glob("/data/craftax-rl/runs/qwen3.5-0.8b-demo/s0-r0/frames/*.png"))]
url = lambda png: "data:image/png;base64," + base64.b64encode(png).decode()
games = {"A": dict(max_think=48, max_reply=20, temperature=1.0), "B": dict(max_think=160, max_reply=20, temperature=1.0)}
finishes = {g: [] for g in games}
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
records = {g: engine.close_session(g, write=False) for g in games}
print("turn endings (finish, budget_forced, thinking tokens):")
for g in games:
    print(f"  game {g}: {finishes[g]}")


def check_caps(g, rec):
    """Check 3: forced turns end their thinking at the cap; every reply has at most max_reply sampled tokens."""
    ids, sampled = rec["ids"].tolist(), rec["sampled"].tolist()
    rs = rec["round_start"].tolist()
    ok = True
    for r in range(len(rs) - 1):
        seg = list(zip(ids[rs[r]:rs[r + 1]], sampled[rs[r]:rs[r + 1]]))
        gen = [(i, s) for i, s in seg if s]
        if rec["forced"][r]:
            ok &= len([1 for i, s in seg if not s and i == chat.think_end]) == 1
        try:
            end = next(k for k, (i, s) in enumerate(seg) if i == chat.think_end)
        except StopIteration:
            continue
        reply = [s for i, s in seg[end + 1:] if s]
        ok &= len(reply) <= games[g]["max_reply"]
        del gen
    return ok


for g, rec in records.items():
    print(f"game {g}: {len(rec['ids'])} tokens, {len(rec['forced'])} rounds, window {rec['window'].tolist()}, "
          f"delta {rec['delta'].tolist()}, forced {rec['forced'].tolist()}, caps ok: {check_caps(g, rec)}")


def trainer_logp(rec, chunk_tokens):
    stream = stream_from_record(rec, chat, dev)
    assert torch.equal(stream.delta().cpu(), rec["delta"]), (stream.delta(), rec["delta"])
    carry, hidden = Carry(), []
    with torch.no_grad():
        for ra, rb in plan_chunks(stream, chunk_tokens):
            emb = torch.cat([model.image_embeds(stream.pixels[r].to(dev), stream.grids[r].to(dev))
                             for r in range(ra, rb)])
            h, _ = forward_chunk(model, stream, carry, ra, rb, emb, grad_ckpt=False)
            hidden.append(h)
    return logp_of(rec, torch.cat(hidden))


def logp_of(rec, hidden):
    idx = torch.nonzero(rec["sampled"]).squeeze(1).to(dev)
    tgt = rec["ids"].long().to(dev)[idx]
    logits = model.logits(hidden[idx - 1]).float()
    return torch.log_softmax(logits, -1).gather(1, tgt[:, None])[:, 0]


def reference_logp(rec):
    """Round by round with dense caches, explicit eviction and fp32 attention."""
    stream = stream_from_record(rec, chat, dev)
    rs, win, deltas = rec["round_start"].tolist(), rec["window"].tolist(), rec["delta"].tolist()
    s = rec["sys_len"]
    segs = [(0, s, None)] + [(rs[r], rs[r + 1], r) for r in range(len(rs) - 1)]
    sys_raw, sys_v, kept = {}, {}, {}
    conv, state = {}, {}
    out = []
    with torch.no_grad():
        for a, b, r in segs:
            emb = None if r is None else model.image_embeds(stream.pixels[r].to(dev), stream.grids[r].to(dev))
            x = model.embed(stream.ids[a:b], emb, model.config.image_token_id)
            cos, sin = model.rope(stream.pos[:, a:b])
            for li, layer in enumerate(model.layers):
                h = layer.input_layernorm(x)
                if layer.kind == "full_attention":
                    attn = layer.self_attn
                    q, k, v, k_raw, gate = attn.project(h, cos, sin)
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
                else:
                    gdn = layer.linear_attn
                    mixed = gdn.in_proj_qkv(h)
                    z, bb, aa = gdn.in_proj_z(h), gdn.in_proj_b(h), gdn.in_proj_a(h)
                    c0 = conv.get(li, mixed.new_zeros(gdn.conv_kernel - 1, gdn.conv_dim))
                    full = torch.cat([c0, mixed])
                    co = F.silu(F.conv1d(full.t()[None], gdn.conv1d.weight, groups=gdn.conv_dim)[0].t())
                    conv[li] = full[-(gdn.conv_kernel - 1):]
                    qq, kk2, vv2 = gdn.split(co)
                    beta, g = gdn.gates(bb, aa)
                    core, state[li] = torch_chunk_gated_delta_rule(qq[None], kk2[None], vv2[None], g[None], beta[None],
                                                                   initial_state=state.get(li), output_final_state=True,
                                                                   use_qk_l2norm_in_kernel=True)
                    x = layer.finish(x, gdn.output(core[0], z))
            out.append(model.norm(x))
    return logp_of(rec, torch.cat(out))


for g, rec in records.items():
    eng = rec["logp"].to(dev)
    ref = reference_logp(rec)
    for name, other in (("trainer, 1 chunk", trainer_logp(rec, 10 ** 9)), ("trainer, ~1 round/chunk", trainer_logp(rec, 1)),
                        ("slow reference", ref)):
        d = (eng - other).abs()
        print(f"game {g}: engine vs {name:24s} |dlogp| mean {d.mean():.4f}  p99 {d.quantile(0.99):.4f}  "
              f"max {d.max():.4f}  ({len(d)} sampled tokens)")
    d = (trainer_logp(rec, 10 ** 9) - ref).abs()
    print(f"game {g}: trainer vs slow reference          |dlogp| mean {d.mean():.4f}  max {d.max():.4f}")
