"""Trainer-side forward: one episode in chunks of whole rounds, with the engine's sliding-window semantics.

Window semantics (identical to the engine): round r sees the system prompt, rounds window[r] .. r-1 in full, and
round r causally. Every token's keys are rotated at its absolute position, except the system prompt's keys, which
round r sees rotated at (original position + delta[r]), where delta[r] is the position span of the evicted rounds.

Between chunks the trainer carries, without gradients (truncated backpropagation):
  - the system prompt's unrotated keys and its values (full-attention layers),
  - the keys and values that later rounds can still see (full-attention layers),
  - the conv and recurrent states (Gated DeltaNet layers).
"""
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from torch.utils.checkpoint import checkpoint

from fla.ops.gated_delta_rule import chunk_gated_delta_rule

from .model import apply_rope
from .tokens import positions

# The RTX 5090 has 99 KB of shared memory per SM; flex_attention's default backward tiles need 112 KB at head_dim 256.
FLEX_OPTIONS = {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_M1": 32, "BLOCK_N1": 32, "BLOCK_M2": 32, "BLOCK_N2": 32,
                "num_stages": 1}
_flex = torch.compile(flex_attention, dynamic=True)


@dataclass
class Stream:
    """Everything about one episode's token stream that the forward pass needs (all on the model's device)."""
    ids: torch.Tensor            # [N] token ids
    pos: torch.Tensor            # [3, N] absolute M-RoPE positions
    round_start: torch.Tensor    # [R + 1] stream index where each round begins; round_start[0] = system length
    window: torch.Tensor         # [R] first round visible to round r
    pixels: list = field(default_factory=list)   # per round: pixel_values of its frame
    grids: list = field(default_factory=list)    # per round: grid_thw of its frame
    window_rounds: int = None    # the engine's window rule (round t sees rounds from t - window_rounds); needed to
                                 # trim the carry after the last round of a game still being played

    @property
    def sys_len(self):
        return int(self.round_start[0])

    def delta(self):
        """Position shift of the system prompt's keys for each round."""
        first_kept = self.round_start[self.window]
        return self.pos[0, first_kept] - self.pos[0, self.sys_len - 1] - 1

    def round_of(self, a, b):
        """Round index of each stream index in [a, b) (-1 for the system prompt)."""
        idx = torch.arange(a, b, device=self.ids.device)
        return torch.searchsorted(self.round_start, idx, right=True) - 1


@dataclass
class Carry:
    sys_k_raw: list = None      # per full layer [S, KVH, hd]
    sys_v: list = None
    win_k: list = None          # per full layer [L, KVH, hd], rotated at absolute positions
    win_v: list = None
    win_idx: torch.Tensor = None  # [L] stream indices of the carried window tokens
    conv: list = None           # per linear layer [kernel-1, C]
    state: list = None          # per linear layer [H, K, V] float32
    pending: dict = None        # the last chunk's keys/values, not yet merged (forward_chunk(update_carry=False))


def stream_from_record(rec, chat, device):
    """An engine session record (engine._record) -> Stream on `device`."""
    ids = rec["ids"].long()
    pos, _ = positions(ids, rec["image_pad"], rec["grid_hw"])
    images = [chat.image(png) for png in rec["pngs"]]
    return Stream(ids=ids.to(device), pos=pos.to(device), round_start=rec["round_start"].to(device),
                  window=rec["window"].to(device), pixels=[p for p, _ in images], grids=[g for _, g in images])


def plan_chunks(stream, chunk_tokens):
    """Split rounds into chunks of about `chunk_tokens` tokens; returns [(round_a, round_b)]."""
    starts = stream.round_start.tolist()
    chunks, a = [], 0
    for r in range(1, len(starts)):
        if starts[r] - starts[a] >= chunk_tokens or r == len(starts) - 1:
            chunks.append((a, r))
            a = r
    return chunks


def _layer_full(layer, x, cos, sin, sys_copies_cos, carry_sys, carry_win, block_mask, chunk_has_sys, keep_from,
                truncate=False):
    """One full-attention layer over the chunk. Returns (output, new sys raw keys/values, chunk keys/values).

    With `truncate`, the chunk's keys/values appear twice: live (seen only by queries of the same round) and detached
    (seen by later rounds), so each round's gradient flows only through its own tokens.
    """
    attn = layer.self_attn
    h = layer.input_layernorm(x)
    q, k, v, k_raw, gate = attn.project(h, cos, sin)
    if chunk_has_sys:
        s = keep_from
        sys_k_raw, sys_v = k_raw[:s], v[:s]
        sys_k0 = k[:s]
    else:
        # The carry may live in CPU RAM: only this layer's slice comes to the GPU, here and again when backward
        # recomputes the layer, so a game's whole carry never sits on the GPU.
        sys_k_raw, sys_v = (t.to(x.device) for t in carry_sys)
        sys_k0 = None
    copy_raw, copy_v = (sys_k_raw.detach(), sys_v.detach()) if truncate else (sys_k_raw, sys_v)
    keys, vals = [], []
    for c, (ccos, csin) in enumerate(sys_copies_cos):
        if c == 0 and sys_k0 is not None:
            continue  # copy 0 of a chunk that contains the system prompt is the prompt itself, below
        keys.append(apply_rope(copy_raw, ccos, csin))
        vals.append(copy_v)
    if carry_win is not None:
        keys.append(carry_win[0].to(x.device))
        vals.append(carry_win[1].to(x.device))
    keys.append(k)
    vals.append(v)
    if truncate:
        keys.append(k.detach())
        vals.append(v.detach())
    kk = torch.cat(keys, 0).transpose(0, 1)[None]
    vv = torch.cat(vals, 0).transpose(0, 1)[None]
    o = _flex(q.transpose(0, 1)[None], kk, vv, block_mask=block_mask, enable_gqa=True, kernel_options=FLEX_OPTIONS)
    o = o[0].transpose(0, 1)
    out = layer.finish(x, attn.output(o, gate))
    return out, sys_k_raw, sys_v, k, v


def _layer_linear(layer, x, conv_state, rec_state):
    gdn = layer.linear_attn
    h = layer.input_layernorm(x)
    mixed = gdn.in_proj_qkv(h)
    z, b, a = gdn.in_proj_z(h), gdn.in_proj_b(h), gdn.in_proj_a(h)
    mixed, new_conv = gdn.conv(mixed, conv_state)
    q, k, v = gdn.split(mixed)
    beta, g = gdn.gates(b, a)
    core, new_state = chunk_gated_delta_rule(q[None].contiguous(), k[None].contiguous(), v[None].contiguous(),
                                             g[None].contiguous(), beta[None].contiguous(),
                                             initial_state=rec_state[None].contiguous(), output_final_state=True,
                                             use_qk_l2norm_in_kernel=True)
    out = layer.finish(x, gdn.output(core[0], z))
    return out, new_conv, new_state[0]


def forward_chunk(model, stream, carry, ra, rb, image_embeds, grad_ckpt=True, truncate_rounds=False, update_carry=True):
    """Hidden states (after the final norm) for rounds [ra, rb) (plus the system prompt when ra == 0).

    Returns (hidden [T, d], a) where a is the stream index of the chunk's first token, and updates `carry`.
    With `truncate_rounds`, a round's gradient flows only through its own tokens (earlier rounds of the chunk are
    constants to it, like the carry). Values are unchanged. With `update_carry=False` the chunk's keys/values are
    left in carry.pending for apply_pending (after backward, or on another device), so the old and the new carry
    need not coexist with the activations.
    """
    dev = model.device
    tc = model.tc
    a = 0 if ra == 0 else int(stream.round_start[ra])
    b = int(stream.round_start[rb])
    s = stream.sys_len
    ids = stream.ids[a:b]
    deepstack = img_idx = None
    if isinstance(image_embeds, tuple):  # Qwen3-VL: (merged features, DeepStack features)
        image_embeds, deepstack = image_embeds
        img_idx = torch.nonzero(ids == model.config.image_token_id).squeeze(1)
    x = model.embed(ids, image_embeds, model.config.image_token_id)
    cos, sin = model.rope(stream.pos[:, a:b])

    # Per-query window metadata.
    q_idx = torch.arange(a, b, device=dev)
    rounds = stream.round_of(a, b)
    in_round = rounds >= 0
    delta_r = stream.delta()
    q_delta = torch.where(in_round, delta_r[rounds.clamp(min=0)], torch.zeros_like(q_idx))
    deltas = torch.unique(q_delta)
    if not bool((deltas == 0).any()):
        deltas = torch.cat([deltas.new_zeros(1), deltas])  # copy 0 always exists; it is simply unused here
    deltas, _ = torch.sort(deltas)
    q_copy = torch.searchsorted(deltas, q_delta)
    q_left = torch.where(in_round, stream.round_start[stream.window[rounds.clamp(min=0)]],
                         torch.full_like(q_idx, b))

    # Keys: [sys copies (copy 0 only when the chunk does not contain the prompt)] + [carried window] + [chunk].
    sys_pos = stream.pos[:, :s]
    copies_cos = [model.rope(sys_pos + d) for d in deltas.tolist()]
    chunk_has_sys = ra == 0
    k_copy, k_idx = [], []
    sys_idx = torch.arange(s, device=dev)
    for c in range(len(copies_cos)):
        if c == 0 and chunk_has_sys:
            continue
        k_copy.append(torch.full((s,), c, device=dev))
        k_idx.append(sys_idx)
    if carry.win_idx is not None and len(carry.win_idx):
        win_idx = carry.win_idx.to(dev)
        k_copy.append(torch.full_like(win_idx, -1))
        k_idx.append(win_idx)
    chunk_copy = torch.full_like(q_idx, -1)
    if chunk_has_sys:
        chunk_copy[:s] = 0
    n_before = sum(len(t) for t in k_copy)
    k_copy.append(chunk_copy)
    k_idx.append(q_idx)
    if truncate_rounds:
        k_copy.append(chunk_copy)
        k_idx.append(q_idx)
    k_copy, k_idx = torch.cat(k_copy), torch.cat(k_idx)
    # Truncation: key groups [other (detached)] + [chunk, live] + [chunk, detached]; -2 = never the query's round.
    k_live = torch.zeros(len(k_idx), dtype=torch.bool, device=dev)
    k_live[n_before:n_before + len(q_idx)] = True
    k_round = torch.full((len(k_idx),), -2, dtype=rounds.dtype, device=dev)
    k_round[n_before:n_before + len(q_idx)] = rounds
    k_round[n_before + len(q_idx):] = rounds if truncate_rounds else -2

    def mask_mod(bb, hh, qi, ki):
        kc, ki_ = k_copy[ki], k_idx[ki]
        causal = ki_ <= q_idx[qi]
        sys_ok = (kc == q_copy[qi]) & causal
        win_ok = (kc < 0) & (ki_ >= q_left[qi]) & causal
        if not truncate_rounds:
            return sys_ok | win_ok
        same = k_round[ki] == rounds[qi]
        return (sys_ok | win_ok) & (k_live[ki] == same)

    # _compile: the eager path materializes [queries x keys] temporaries (gigabytes for long windows).
    block_mask = create_block_mask(mask_mod, 1, 1, len(q_idx), len(k_idx), device=dev, BLOCK_SIZE=128, _compile=True)

    has_win = carry.win_idx is not None and len(carry.win_idx) > 0
    new_sys_raw, new_sys_v, chunk_k, chunk_v = [], [], [], []
    new_conv, new_state = [], []
    fi = li = 0
    for index, layer in enumerate(model.layers):
        if layer.kind == "full_attention":
            carry_sys = None if chunk_has_sys else (carry.sys_k_raw[fi], carry.sys_v[fi])
            carry_win = (carry.win_k[fi], carry.win_v[fi]) if has_win else None
            fn = lambda x_, l=layer, cs=carry_sys, cw=carry_win: _layer_full(
                l, x_, cos, sin, copies_cos, cs, cw, block_mask, chunk_has_sys, s, truncate_rounds)
            x, sk, sv, kc, vc = checkpoint(fn, x, use_reentrant=False) if grad_ckpt else fn(x)
            new_sys_raw.append(sk.detach())
            new_sys_v.append(sv.detach())
            chunk_k.append(kc.detach())
            chunk_v.append(vc.detach())
            fi += 1
            if deepstack is not None:
                x = model.deepstack_add(x, index, img_idx, deepstack)
        else:
            if carry.conv is None:
                gdn = layer.linear_attn
                conv0 = x.new_zeros(gdn.conv_kernel - 1, gdn.conv_dim)
                st0 = torch.zeros(gdn.heads, gdn.k_dim, gdn.v_dim, device=dev, dtype=torch.float32)
            else:
                conv0, st0 = carry.conv[li], carry.state[li]
            fn = lambda x_, l=layer, c0=conv0, s0=st0: _layer_linear(l, x_, c0, s0)
            x, cv, st = checkpoint(fn, x, use_reentrant=False) if grad_ckpt else fn(x)
            new_conv.append(cv.detach())
            new_state.append(st.detach())
            li += 1
    hidden = model.norm(x)

    # Carry what later rounds can still see.
    if rb < len(stream.window):
        keep_from = int(stream.round_start[stream.window[rb]])
    elif stream.window_rounds is not None:  # game still running: the next round's window follows the engine's rule
        keep_from = int(stream.round_start[max(0, rb - stream.window_rounds)])
    else:
        keep_from = b
    carry.pending = dict(k=chunk_k, v=chunk_v, idx=q_idx, keep_from=keep_from, sys_len=s,
                         sys=(new_sys_raw, new_sys_v) if chunk_has_sys else None)
    carry.conv, carry.state = new_conv, new_state
    if update_carry:
        apply_pending(carry)
    return hidden, a


def apply_pending(carry, device=None):
    """Append the last chunk's keys/values (carry.pending) to the carry and drop what later rounds cannot see.

    The result lives on `device` (default: where the carry already is, else where the chunk is).
    """
    p = carry.pending
    carry.pending = None
    if device is not None:
        dev = torch.device(device)
    else:
        dev = carry.win_idx.device if carry.win_idx is not None else p["idx"].device
    if carry.win_idx is not None and carry.win_idx.device != dev:
        carry.win_idx = carry.win_idx.to(dev)
        carry.win_k = [t.to(dev) for t in carry.win_k]
        carry.win_v = [t.to(dev) for t in carry.win_v]
    if p["sys"] is not None:
        carry.sys_k_raw = [t.to(dev) for t in p["sys"][0]]
        carry.sys_v = [t.to(dev) for t in p["sys"][1]]
    idx = p["idx"].to(dev)
    has_win = carry.win_idx is not None and len(carry.win_idx) > 0
    win_idx = torch.cat([carry.win_idx, idx]) if has_win else idx
    keep = (win_idx >= p["keep_from"]) & (win_idx >= p["sys_len"])
    old = keep[:len(win_idx) - len(idx)]
    new = keep[len(win_idx) - len(idx):]
    win_k, win_v = [], []
    for i in range(len(p["k"])):
        k_new, v_new = p["k"][i][new.to(p["k"][i].device)].to(dev), p["v"][i][new.to(p["v"][i].device)].to(dev)
        if has_win:
            k_new = torch.cat([carry.win_k[i][old], k_new], 0)
            v_new = torch.cat([carry.win_v[i][old], v_new], 0)
        win_k.append(k_new)
        win_v.append(v_new)
    carry.win_k, carry.win_v, carry.win_idx = win_k, win_v, win_idx[keep]
