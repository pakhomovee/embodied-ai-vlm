"""Training any trajectory: carry rebuild and the PPO-clipped loss.

    python scripts/test_rebuild_vl.py --run runs/vl-001 [--layers 2] [--gpu-fraction 0.3]

1. token_terms_ppo (CPU, toy model): with the sampler's log-probs equal to the trainer's (ratio 1) it equals the plain
   Score Centering loss and gradient; tokens whose ratio left the clip range in the advantage's direction get no
   gradient and are counted; other tokens are weighted by their ratio.
2. (GPU, small float32 model, learning rate 0) A game trained block by block, and the same game rebuilt forward only
   from its recorded rounds (one record cut from rollout.pt, different chunking), then trained on its next block, give
   the same gradient and carry; so does a replay game (another id) rebuilt through records.game_rounds.
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.records import game_rounds, load, n_rounds, slice_record  # noqa: E402
from craftax_rl.trainer import token_terms  # noqa: E402
from craftax_rl.trainer_vl import StreamTrainer, token_terms_ppo  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", default="runs/vl-001")
ap.add_argument("--model", default="/data/models/Qwen3-VL-8B-Thinking")
ap.add_argument("--layers", type=int, default=2)
ap.add_argument("--chunk-tokens", type=int, default=1024)
ap.add_argument("--gpu-fraction", type=float, default=1.0, help="cap on this process's share of the GPU")
ap.add_argument("--cpu-only", action="store_true", help="only check 1")
args = ap.parse_args()
ok = True

# 1. PPO-clipped terms on a toy model.
torch.manual_seed(0)


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.randn(16, 50) * 0.3)

    def logits(self, h):
        return h @ self.w


toy, n = Toy(), 40
hidden, targets = torch.randn(n, 16), torch.randint(0, 50, (n,))
topk_ids = torch.randint(0, 50, (n, 8))
adv = torch.where(torch.arange(n) % 2 == 0, 0.7, -0.4)
with torch.no_grad():
    lp = torch.log_softmax(toy.logits(hidden), -1)
    lp_y, topk_logp = lp.gather(1, targets[:, None])[:, 0], lp.gather(1, topk_ids).half()


def grad_of(fn, *a):
    toy.zero_grad()
    out = fn(toy, hidden, targets, *a)
    out[0].backward()
    return out, toy.w.grad.clone()


(l0, *_), g0 = grad_of(token_terms, lp_y, topk_ids, topk_logp, adv)
(l1, _, _, c1), g1 = grad_of(token_terms_ppo, lp_y, topk_ids, topk_logp, adv, 0.2)
ok1 = torch.allclose(l0, l1, atol=1e-5) and torch.allclose(g0, g1, atol=1e-5) and int(c1) == 0
# Sampler 0.5 nats less likely than the trainer: ratio e^0.5 > 1.2, so positive-advantage tokens are clipped and
# negative-advantage tokens are weighted by e^0.5.
(l2, _, _, c2), g2 = grad_of(token_terms_ppo, lp_y - 0.5, topk_ids, topk_logp, adv, 0.2)
neg = adv < 0
(l3, *_), g3 = grad_of(token_terms, lp_y, topk_ids, topk_logp, adv * neg * torch.exp(torch.tensor(0.5)))
ok1 &= int(c2) == int((adv > 0).sum()) and torch.allclose(l2, l3, atol=1e-5) and torch.allclose(g2, g3, atol=1e-5)
print(f"1. PPO-clipped terms: ratio 1 equals the plain loss, clipped tokens counted and dropped: {ok1}")
ok &= ok1
if args.cpu_only:
    print("PASS" if ok else "FAIL")
    sys.exit(0)

# 2. Rebuild on the GPU.
run = Path(args.run).resolve()
games = sorted((p for p in run.glob("g*/rollout.pt")), key=lambda p: p.stat().st_size)
whole = gid = None
for p in games:
    rec = load(p)
    if n_rounds(rec) >= 12:
        whole, gid = rec, p.parent.name
        break
assert whole is not None, "no finished game with 12 rounds"
blocks = [dict(slice_record(whole, a, a + 4), gid=gid) for a in (0, 4, 8)]
advs = [[0.3, 0.0, -0.2, 0.0], [0.0, 0.1, 0.0, 0.0], [0.5, 0.0, -0.3, 0.2]]
norm = sum(int(b["sampled"].sum()) for b in blocks)
torch.cuda.set_per_process_memory_fraction(args.gpu_fraction, 0)
tr = StreamTrainer(args.model, "cuda:0", lr=0.0, chunk_tokens=args.chunk_tokens, dtype=torch.float32,
                   num_layers=args.layers)


def grads():
    tr.offload.flush()
    torch.cuda.synchronize()
    out = [s.clone() for s in tr.sums]
    for s in tr.sums:
        s.zero_()
    return out


def rel(a, b):
    num = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(x - y) for x, y in zip(a, b)]))
    den = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(x) for x in a]))
    return float(num / den.clamp(min=1e-30))


def carry_diff(a, b):
    """Relative difference of all carry tensors (different chunking changes float32 rounding)."""
    xs = [(x.float(), y.float()) for name in ("win_k", "win_v", "sys_k_raw", "sys_v")
          for x, y in zip(getattr(a, name) or [], getattr(b, name) or [])]
    return rel([x for x, _ in xs], [y for _, y in xs]) if xs else 0.0


tr.block(blocks[0], advs[0], norm)
tr.block(blocks[1], advs[1], norm)
grads()
st_a = tr.block(blocks[2], advs[2], norm)
g_a, c_a = grads(), tr.games[gid].carry
tr.end_game(gid)
tr.rebuild_game(gid, [slice_record(whole, 0, 8)])
tr.block(blocks[2], advs[2], norm)
g_b, c_b = grads(), tr.games[gid].carry
recs = game_rounds(run, gid, 0, 8)
tr.rebuild_game("rp-test", recs)
tr.block(dict(blocks[2], gid="rp-test"), advs[2], norm)
g_c, c_c = grads(), tr.games["rp-test"].carry
r_b, r_c = rel(g_a, g_b), rel(g_a, g_c)
d_b, d_c = carry_diff(c_a, c_b), carry_diff(c_a, c_c)
print(f"2. {gid}: block 2 after streaming vs after rebuild: gradient relative difference {r_b:.2e}, carry "
      f"relative difference {d_b:.2e}; replay game via game_rounds ({len(recs)} records): {r_c:.2e}, {d_c:.2e}; "
      f"clipped {st_a['clipped']} of {st_a['trained']} trained tokens (2-layer model vs the engine: expected many)")
ok &= r_b < 1e-5 and r_c < 1e-5 and d_b < 1e-4 and d_c < 1e-4
print("PASS" if ok else "FAIL")
