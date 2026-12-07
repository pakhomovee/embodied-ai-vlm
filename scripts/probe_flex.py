"""Can flex_attention run forward and backward on this GPU with Qwen3.5's head size (256) and GQA 8/2?"""
import time

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

torch.manual_seed(0)
dev = "cuda"
H, KVH, D = 8, 2, 256
Q, K = 8192, 24576
q = torch.randn(1, H, Q, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
k = torch.randn(1, KVH, K, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
v = torch.randn(1, KVH, K, D, device=dev, dtype=torch.bfloat16, requires_grad=True)
q_idx_abs = torch.arange(K - Q, K, device=dev)
left = (q_idx_abs - 12000).clamp(min=0)


def mask_mod(b, h, qi, ki):
    return (ki <= q_idx_abs[qi]) & (ki >= left[qi])


bm = create_block_mask(mask_mod, 1, 1, Q, K, device=dev)
fa = torch.compile(flex_attention, dynamic=False)
for opts in ({"BLOCK_M1": 32, "BLOCK_N1": 64, "BLOCK_M2": 64, "BLOCK_N2": 32, "num_stages": 1},
             {"BLOCK_M1": 32, "BLOCK_N1": 32, "BLOCK_M2": 32, "BLOCK_N2": 32, "num_stages": 1},
             {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_M1": 32, "BLOCK_N1": 32, "BLOCK_M2": 32, "BLOCK_N2": 32, "num_stages": 1}):
    try:
        out, lse = fa(q, k, v, block_mask=bm, enable_gqa=True, return_lse=True, kernel_options=opts)
        (out.float().square().mean() + lse.mean()).backward()
        torch.cuda.synchronize()
        t = time.time()
        for _ in range(3):
            out, lse = fa(q, k, v, block_mask=bm, enable_gqa=True, return_lse=True, kernel_options=opts)
            (out.float().square().mean() + lse.mean()).backward()
        torch.cuda.synchronize()
        dt = (time.time() - t) / 3
        # Reference on a slice of queries.
        sl = slice(Q - 256, Q)
        qq = q[:, :, sl].detach().float()
        kk = k.detach().float().repeat_interleave(H // KVH, 1)
        vv = v.detach().float().repeat_interleave(H // KVH, 1)
        s = qq @ kk.transpose(-1, -2) / D ** 0.5
        ki = torch.arange(K, device=dev)
        m = (ki[None] <= q_idx_abs[sl, None]) & (ki[None] >= left[sl, None])
        s = s.masked_fill(~m, float("-inf"))
        ref = torch.softmax(s, -1) @ vv
        err = (out[:, :, sl].float() - ref).abs().max().item()
        print(f"opts={opts}: ok, fwd+bwd {dt*1000:.1f} ms, max err {err:.4f}, lse grad ok={q.grad is not None}")
    except Exception as e:
        print(f"opts={opts}: FAILED {type(e).__name__}: {str(e)[:400]}")
    q.grad = k.grad = v.grad = None
