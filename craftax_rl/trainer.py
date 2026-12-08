"""GRPO trainer for Qwen3.5 on engine rollouts (PEAR recipe).

- Model weights stay bf16 (the engine's exact computation); AdamW updates a float32 master copy, into which each
  chunk's gradients are accumulated.
- An episode is processed in order, in chunks of whole rounds (qwen35.chunked), with the engine's window semantics
  and truncated backpropagation between chunks.
- Loss: REINFORCE with the group-normalized episode advantage on every sampled token, Score Centering against the
  sampler's top-k log-probabilities (Marek & Ryabinin 2026, eq. 8), averaged over all sampled tokens of the batch.
  No PPO clipping, no KL, no entropy bonus.
"""
import math
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

from .qwen35.chunked import Carry, forward_chunk, plan_chunks, stream_from_record
from .qwen35.model import Qwen35
from .qwen35.tokens import Chat

EPS = 1e-6


def token_terms(model, hidden, targets, samp_logp, topk_ids, topk_logp, adv):
    """Per-token loss terms for one slice of sampled tokens. hidden [n, d] predicts targets [n]."""
    logits = model.logits(hidden).float()
    lp = torch.log_softmax(logits, -1)
    lp_y = lp.gather(1, targets[:, None])[:, 0]
    lp_h = lp.gather(1, topk_ids)
    q_h = topk_logp.float().exp()
    p_h = lp_h.exp()
    rho = (1 - q_h.sum(-1)).clamp(min=EPS) / (1 - p_h.sum(-1)).clamp(min=EPS)
    resid = (q_h - rho[:, None] * p_h).detach()
    corr = (resid * lp_h).sum(-1)
    loss = -(adv * (lp_y - corr)).sum()
    with torch.no_grad():
        entropy = -(lp.exp() * lp).sum(-1).sum()
        diff = (lp_y - samp_logp).abs().sum()
    return loss, entropy, diff, lp_y.detach()


class Trainer:
    def __init__(self, model_dir, device="cuda", lr=1e-6, weight_decay=0.01, betas=(0.9, 0.999), grad_clip=1.0,
                 chunk_tokens=16384, slice_tokens=512, window_budget=45000):
        self.device = torch.device(device)
        self.model = Qwen35.load(model_dir, self.device)
        self.model.train()
        self.chat = Chat(model_dir)
        self.params = [p for p in self.model.parameters()]
        self.master = [p.detach().float().clone().requires_grad_(True) for p in self.params]
        self.opt = torch.optim.AdamW(self.master, lr=lr, betas=betas, weight_decay=weight_decay, eps=1e-8)
        self.grad_clip = grad_clip
        self.chunk_tokens, self.slice_tokens, self.window_budget = chunk_tokens, slice_tokens, window_budget
        self.version = 0

    def load_state(self, path):
        state = torch.load(path, map_location=self.device, weights_only=False)
        for m, s in zip(self.master, state["master"]):
            m.data.copy_(s)
        self.opt.load_state_dict(state["opt"])
        self.version = state["version"]
        self._sync_params()
        return state

    def save_state(self, path, extra=None):
        torch.save(dict(master=[m.detach() for m in self.master], opt=self.opt.state_dict(), version=self.version,
                        **(extra or {})), path)

    def _sync_params(self):
        with torch.no_grad():
            for p, m in zip(self.params, self.master):
                p.copy_(m)

    def _accumulate(self):
        for p, m in zip(self.params, self.master):
            if p.grad is not None:
                if m.grad is None:
                    m.grad = p.grad.float()
                else:
                    m.grad.add_(p.grad)
                p.grad = None

    def episode(self, rec, adv, norm, backward=True):
        """Forward (and backward) one episode. `adv` is its advantage, `norm` the batch's sampled-token count.

        Returns stats: tokens processed, sampled tokens, summed entropy and |sampler - trainer| log-prob gap, loss.
        """
        m, dev = self.model, self.device
        stream = stream_from_record(rec, self.chat, dev)
        sampled = rec["sampled"].to(dev)
        idx_all = torch.nonzero(sampled).squeeze(1)
        targets_all = stream.ids[idx_all]
        samp_logp = rec["logp"].to(dev)
        topk_ids = rec["topk_ids"].to(dev).long()
        topk_logp = rec["topk_logp"].to(dev)
        if isinstance(adv, list):
            from .credit import sampled_advantages
            values = sampled_advantages(rec["round_start"].tolist(), idx_all.tolist(), adv)
            adv_t = torch.tensor(values, device=dev, dtype=torch.float32)
        else:
            adv_t = torch.full((len(idx_all),), float(adv), device=dev)
        carry = Carry()
        st = dict(tokens=0, sampled=0, entropy=0.0, logp_diff=0.0, loss=0.0, rounds=len(rec["forced"]))
        lp_all = []
        ctx = torch.enable_grad() if backward else torch.no_grad()
        # Memory grows with chunk length times the window it attends to: shrink chunks for long windows.
        rs = stream.round_start
        window_tokens = int((rs[1:] - rs[stream.window]).max()) if len(stream.window) else 0
        chunk = int(min(self.chunk_tokens, max(2048, self.chunk_tokens * self.window_budget / max(1, window_tokens))))
        st["chunk_tokens"] = chunk
        with ctx:
            for ra, rb in plan_chunks(stream, chunk):
                pix = torch.cat([stream.pixels[r] for r in range(ra, rb)])
                grid = torch.cat([stream.grids[r] for r in range(ra, rb)])
                emb = m.image_embeds(pix, grid, grad_ckpt=backward)
                hidden, a = forward_chunk(m, stream, carry, ra, rb, emb, grad_ckpt=backward)
                b = a + hidden.shape[0]
                lo = int(torch.searchsorted(idx_all, torch.tensor(a, device=dev)))
                hi = int(torch.searchsorted(idx_all, torch.tensor(b, device=dev)))
                st["tokens"] += hidden.shape[0]
                total = 0.0
                for s0 in range(lo, hi, self.slice_tokens):
                    s1 = min(hi, s0 + self.slice_tokens)
                    pos = idx_all[s0:s1] - 1 - a
                    args = (hidden[pos], targets_all[s0:s1], samp_logp[s0:s1], topk_ids[s0:s1], topk_logp[s0:s1], adv_t[s0:s1])
                    if backward:
                        loss, ent, diff, lpy = checkpoint(token_terms, m, *args, use_reentrant=False)
                    else:
                        loss, ent, diff, lpy = token_terms(m, *args)
                    total = total + loss / norm
                    st["entropy"] += float(ent)
                    st["logp_diff"] += float(diff)
                    lp_all.append(lpy)
                st["sampled"] += hi - lo
                if backward and torch.is_tensor(total):
                    total.backward()
                    self._accumulate()
                st["loss"] += float(total.detach()) if torch.is_tensor(total) else total
        st["logp"] = torch.cat(lp_all) if lp_all else torch.zeros(0, device=dev)
        return st

    def all_reduce_grads(self):
        """Sum the master gradients over trainer processes (every process then takes the same optimizer step)."""
        import torch.distributed as dist
        for m in self.master:
            if m.grad is None:
                m.grad = torch.zeros_like(m)
        bucket, size = [], 0
        for m in self.master + [None]:
            if m is not None:
                bucket.append(m)
                size += m.numel()
            if bucket and (m is None or size >= 64 * 2 ** 20):
                flat = torch.cat([b.grad.view(-1) for b in bucket])
                dist.all_reduce(flat)
                offset = 0
                for b in bucket:
                    b.grad.copy_(flat[offset:offset + b.numel()].view_as(b))
                    offset += b.numel()
                bucket, size = [], 0

    def step(self):
        """Clip, AdamW step on the float32 master weights, copy back to bf16. Returns the gradient norm."""
        grads = [m.grad for m in self.master if m.grad is not None]
        norm = torch.nn.utils.clip_grad_norm_(self.master, self.grad_clip) if grads else torch.tensor(0.0)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self._sync_params()
        self.version += 1
        return float(norm)

    def export(self, directory):
        """Write the bf16 weights for the engines; returns the file path."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"weights_v{self.version}.safetensors"
        tmp = path.with_suffix(".tmp")
        save_file({n: p.detach().contiguous() for n, p in self.model.named_parameters()}, str(tmp))
        tmp.replace(path)
        for old in directory.glob("weights_v*.safetensors"):
            if old != path and int(old.stem.split("_v")[1]) < self.version - 2:
                old.unlink(missing_ok=True)
        return path


def group_advantages(returns):
    """GRPO: (R - mean) / std within the group; None when every return is equal (DAPO filter)."""
    n = len(returns)
    mean = sum(returns) / n
    var = sum((r - mean) ** 2 for r in returns) / max(1, n - 1)
    std = math.sqrt(var)
    if std < 1e-8:
        return None
    return [(r - mean) / (std + EPS) for r in returns]


def now():
    return time.time()
