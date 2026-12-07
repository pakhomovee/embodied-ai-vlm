"""The engine's Triton kernels against plain PyTorch."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.qwen35.kernels import gdn_decode, paged_attention  # noqa: E402

torch.manual_seed(0)
dev = "cuda"
H, KVH, D, BS, NSYSB, RING = 8, 2, 256, 64, 4, 40
NB = 600

kc = torch.randn(NB, KVH, BS, D, device=dev, dtype=torch.bfloat16)
vc = torch.randn(NB, KVH, BS, D, device=dev, dtype=torch.bfloat16)
free = list(torch.randperm(NB).tolist())

# Three games: (sys_len, win_lo, length).
games = [(200, 200, 900), (130, 1500, 2300), (250, 250, 251)]
table = torch.full((len(games), NSYSB + RING), -1, dtype=torch.int32, device=dev)
for g, (s, lo, n) in enumerate(games):
    for t in range((s + BS - 1) // BS):
        table[g, t] = free.pop()
    for lb in range((lo - s) // BS, (n - 1 - s) // BS + 1):
        table[g, NSYSB + lb % RING] = free.pop()
sys_len = torch.tensor([s for s, _, _ in games], dtype=torch.int32, device=dev)
win_lo = torch.tensor([lo for _, lo, _ in games], dtype=torch.int32, device=dev)


def gather(g, idx):
    s = games[g][0]
    out_k, out_v = [], []
    for i in idx.tolist():
        if i < s:
            blk, off = table[g, i // BS], i % BS
        else:
            j = i - s
            blk, off = table[g, NSYSB + (j // BS) % RING], j % BS
        out_k.append(kc[blk, :, off])
        out_v.append(vc[blk, :, off])
    return torch.stack(out_k), torch.stack(out_v)


def reference(g, q, qi):
    s, lo, _ = games[g]
    idx = torch.arange(qi + 1) if qi < s else torch.cat([torch.arange(s), torch.arange(lo, qi + 1)])
    k, v = gather(g, idx)
    k = k.float().repeat_interleave(H // KVH, 1)
    v = v.float().repeat_interleave(H // KVH, 1)
    sc = torch.einsum("hd,khd->hk", q.float(), k) / D ** 0.5
    return torch.einsum("hk,khd->hd", torch.softmax(sc, -1), v)


for mode, block_q, splits in (("decode", 4, 16), ("prefill", 16, 1), ("prefill-split", 16, 4)):
    if mode == "decode":
        per_game = [[n - 1] for _, _, n in games]
    else:
        per_game = [list(range(n - 37, n)) for _, _, n in games]
    q_idx = torch.tensor([i for qs in per_game for i in qs], dtype=torch.int32, device=dev)
    q = torch.randn(len(q_idx), H, D, device=dev, dtype=torch.bfloat16)
    tg, t0, tn, row = [], [], [], 0
    for g, qs in enumerate(per_game):
        for a in range(0, len(qs), block_q):
            tg.append(g)
            t0.append(row + a)
            tn.append(min(block_q, len(qs) - a))
        row += len(qs)
    T = lambda x: torch.tensor(x, dtype=torch.int32, device=dev)
    o = paged_attention(q, kc, vc, T(tg), T(t0), T(tn), q_idx, table, sys_len, win_lo, NSYSB, RING, block_q, splits)
    err, row = 0.0, 0
    for g, qs in enumerate(per_game):
        for i in qs:
            err = max(err, (o[row].float() - reference(g, q[row], i)).abs().max().item())
            row += 1
    print(f"paged attention {mode:14s} max |err| {err:.4f}")

# Gated DeltaNet decode vs the step-by-step formula (Hugging Face's torch_recurrent_gated_delta_rule).
B, HV, K, V, SLOTS = 5, 16, 128, 128, 9
slots = torch.tensor([3, 0, 7, 1, 8], dtype=torch.int32, device=dev)
state = torch.randn(SLOTS, HV, K, V, device=dev) * 0.1
ref_state = state.clone()
for step in range(3):
    q = torch.randn(B, HV, K, device=dev, dtype=torch.bfloat16)
    k = torch.randn(B, HV, K, device=dev, dtype=torch.bfloat16)
    v = torch.randn(B, HV, V, device=dev, dtype=torch.bfloat16)
    g = -torch.rand(B, HV, device=dev)
    beta = torch.rand(B, HV, device=dev, dtype=torch.bfloat16)
    o = gdn_decode(q, k, v, g, beta, state, slots)
    qf = torch.nn.functional.normalize(q.float(), dim=-1, eps=1e-6) / K ** 0.5
    kf = torch.nn.functional.normalize(k.float(), dim=-1, eps=1e-6)
    s = ref_state[slots.long()] * g.exp()[..., None, None]
    delta = (v.float() - (s * kf[..., None]).sum(-2)) * beta.float()[..., None]
    s = s + kf[..., None] * delta[..., None, :]
    ref_o = (s * qf[..., None]).sum(-2)
    ref_state[slots.long()] = s
    print(f"gdn decode step {step}: output max |err| {(o.float() - ref_o).abs().max():.5f}, "
          f"state max |err| {(state - ref_state).abs().max():.6f}")
