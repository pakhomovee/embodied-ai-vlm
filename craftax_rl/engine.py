"""Rollout engine for Qwen3.5: one persistent session (KV cache + recurrent state) per game.

- Each turn prefills only the new user message and frame. Before that, rounds older than `window_rounds` are evicted:
  their KV blocks are freed and the system prompt's keys are re-rotated (from their stored unrotated copy) so the kept
  rounds sit right after the prompt in position space. The Gated DeltaNet state keeps the whole history.
- All sessions decode together, one token per GPU step, through CUDA graphs captured per batch-size bucket.
- Thinking is capped (budget forcing inserts "\n</think>\n\n"), the reply after it is capped, and the template's
  closing tokens are fed. Inserted tokens are context only: they get no log-probability and no loss.
- For RL, every sampled token keeps its log-probability, the sampler's top-k log-probabilities (for Score Centering)
  and the weight version; a session's record is written to `<session>/rollout.pt` when it closes.
"""
import base64
import json
import math
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from fla.ops.gated_delta_rule import chunk_gated_delta_rule
from safetensors import safe_open

from .qwen35.kernels import gdn_decode, paged_attention
from .qwen35.model import Qwen35, apply_rope
from .qwen35.tokens import Chat, positions
from .qwen3vl.model import Qwen3VL

BS = 64              # tokens per KV block
NSYSB = 16           # block-table entries reserved for the system prompt (up to 1,024 tokens)
TOPK = 32            # sampler log-probabilities kept per token (Score Centering)
BUCKETS = (1, 2, 4, 8, 12, 16, 24, 32, 40, 48, 64, 80, 96, 128)


class Detok:
    """Incremental detokenization with a prefix/read window (as in vLLM)."""

    def __init__(self, tok):
        self.tok, self.ids, self.prefix, self.read = tok, [], 0, 0

    def push(self, token):
        self.ids.append(token)

    def flush(self):
        before = self.tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=False)
        after = self.tok.decode(self.ids[self.prefix:], skip_special_tokens=False)
        if len(after) > len(before) and not after.endswith("\ufffd"):
            self.prefix, self.read = self.read, len(self.ids)
            return after[len(before):]
        return ""


@dataclass
class Turn:
    events: queue.Queue
    max_think: int
    max_reply: int
    temperature: float
    prompt_tokens: int
    feed: list = field(default_factory=list)       # tokens to feed next: (id, sampled)
    phase: str = "think"
    think_count: int = 0
    reply_count: int = 0
    sampled: int = 0
    closing: bool = False
    forced: bool = False
    finish: str = None
    think: Detok = None
    reply: Detok = None
    pending_flush: int = 0


@dataclass
class Session:
    sid: str
    slot: int
    sys_len: int
    sys_k_raw: list
    sys_pos: torch.Tensor
    sys_blocks: list
    length: int
    next_pos: int
    started: float
    ring: dict = field(default_factory=dict)       # logical block -> physical block
    lo_round: int = 0
    rounds: list = field(default_factory=list)     # stream index where each round starts
    round_pos: list = field(default_factory=list)  # time position where each round starts
    window: list = field(default_factory=list)
    deltas: list = field(default_factory=list)
    forced: list = field(default_factory=list)
    pngs: list = field(default_factory=list)
    ids: list = field(default_factory=list)
    sampled: list = field(default_factory=list)
    logp: list = field(default_factory=list)
    topk_ids: list = field(default_factory=list)
    topk_logp: list = field(default_factory=list)
    versions: list = field(default_factory=list)
    pending: tuple = None                          # ((png, ids, pixels, grid), None, params, events) awaiting prefill
    pending_since: float = 0.0
    submitted: int = 0                             # turns accepted so far; a request's "turn" must equal it
    idle_since: float = 0.0                        # when the last turn finished (swap-out order)
    turn: Turn = None
    swapped: dict = None
    grid_hw: tuple = None

    @property
    def win_lo(self):
        return self.rounds[self.lo_round] if self.rounds else self.sys_len


class Engine:
    def __init__(self, model_dir, device="cuda", max_games=64, window_rounds=100, max_round_tokens=1600,
                 kv_reserve_gb=3.0, decode_splits=16, prefill_splits=4, use_graphs=True, model=None,
                 prefill_batch=8, prefill_wait=0.3, window_tokens=None, max_kv_tokens=None, spare_blocks=64):
        self.device = torch.device(device)
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        torch.cuda.set_device(self.device)
        self.model = model if model is not None else load_model(model_dir, self.device)
        self.model.eval().requires_grad_(False)
        self.chat = Chat(model_dir)
        self.tok = self.chat.tok
        tc = self.model.tc
        self.window_rounds = window_rounds
        # Also evict the oldest rounds while the window (plus the new turn and a full round of generation) would
        # exceed this many tokens, so one game with long rounds cannot outgrow the KV pool.
        self.window_tokens, self.max_round_tokens = window_tokens, max_round_tokens
        self.kvh, self.hd = tc.num_key_value_heads, tc.head_dim
        self.nf, self.nl = len(self.model.full_layers), len(self.model.linear_layers)
        self.ring = math.ceil((window_rounds + 1) * max_round_tokens / BS) + 2
        self.max_games = max_games
        self.dummy = max_games
        self.decode_splits, self.prefill_splits = decode_splits, prefill_splits
        self.prefill_batch, self.prefill_wait = prefill_batch, prefill_wait
        self.version = 0

        slots = max_games + 1
        if self.nl:
            gdn = self.model.layers[self.model.linear_layers[0]].linear_attn
            self.state = torch.zeros(self.nl, slots, gdn.heads, gdn.k_dim, gdn.v_dim, device=self.device)
            self.conv = torch.zeros(self.nl, slots, gdn.conv_kernel - 1, gdn.conv_dim, device=self.device,
                                    dtype=torch.bfloat16)
        else:
            # Attention-only model (Qwen3-VL): empty state pools, so the per-slot state copies below are no-ops.
            self.state = torch.zeros(0, slots, 1, device=self.device)
            self.conv = torch.zeros(0, slots, 1, device=self.device, dtype=torch.bfloat16)
        self.table = torch.zeros(slots, NSYSB + self.ring, dtype=torch.int32, device=self.device)
        self.sys_len_t = torch.ones(slots, dtype=torch.int32, device=self.device)
        self.win_lo_t = torch.ones(slots, dtype=torch.int32, device=self.device)

        torch.cuda.empty_cache()
        free = torch.cuda.mem_get_info(self.device)[0] - kv_reserve_gb * 2 ** 30
        per_block = self.nf * 2 * self.kvh * BS * self.hd * 2
        self.num_blocks = int(free // per_block)
        if max_kv_tokens:  # tests: a small pool forces swapping
            self.num_blocks = min(self.num_blocks, max_kv_tokens // BS)
        # Free blocks kept beyond a session's needs when admitting or resuming one (room for decoding to grow).
        self.spare_blocks = spare_blocks
        self.kc = torch.zeros(self.nf, self.num_blocks, self.kvh, BS, self.hd, device=self.device, dtype=torch.bfloat16)
        self.vc = torch.zeros_like(self.kc)
        self.free = list(range(self.num_blocks - 1, 0, -1))   # block 0 is the dummy slot's scratch block
        self.free_slots = list(range(max_games - 1, -1, -1))
        self.sessions = {}
        self.waiting = []          # turns of sessions that could not get a slot yet
        self.inbox = queue.Queue()
        self.sys_cache = {}
        self.stats = dict(generated=0, steps=0, prefills=0, swaps=0, started=time.time())

        self.use_graphs = use_graphs
        self.graphs = {}
        nb = BUCKETS[-1]
        dev = self.device
        self.d_tokens = torch.zeros(nb, dtype=torch.long, device=dev)
        self.d_pos = torch.zeros(3, nb, dtype=torch.long, device=dev)
        self.d_slots = torch.full((nb,), self.dummy, dtype=torch.int32, device=dev)
        self.d_qidx = torch.zeros(nb, dtype=torch.int32, device=dev)
        self.d_wblk = torch.zeros(nb, dtype=torch.long, device=dev)
        self.d_woff = torch.zeros(nb, dtype=torch.long, device=dev)
        self.d_temp = torch.ones(nb, device=dev)
        self.d_q0 = torch.arange(nb, dtype=torch.int32, device=dev)
        self.d_nq = torch.ones(nb, dtype=torch.int32, device=dev)
        self.graph_pool = torch.cuda.graph_pool_handle() if use_graphs else None
        self.max_slot_batch = min(nb, max_games)

    # ------------------------------------------------------------------ block management

    def _alloc(self):
        return self.free.pop()

    def _ring_block(self, s, i):
        """Physical block for stream index i (>= sys_len) of session s, allocating it if needed."""
        lb = (i - s.sys_len) // BS
        blk = s.ring.get(lb)
        if blk is None:
            if (i - s.win_lo) // BS + 1 >= self.ring:
                raise RuntimeError(f"session {s.sid}: window exceeds the ring ({self.ring} blocks)")
            blk = self._alloc()
            s.ring[lb] = blk
            self.table[s.slot, NSYSB + lb % self.ring] = blk
        return blk

    def _blocks_needed(self, s, n):
        """New blocks session s needs to append n tokens."""
        first = (s.length - s.sys_len) // BS if s.length > s.sys_len else 0
        last = (s.length + n - 1 - s.sys_len) // BS
        have = sum(1 for lb in range(first, last + 1) if lb in s.ring)
        return last - first + 1 - have

    def _evict(self, s, new_lo_round):
        old_lb = (s.win_lo - s.sys_len) // BS
        s.lo_round = new_lo_round
        new_lb = (s.win_lo - s.sys_len) // BS
        for lb in range(old_lb, new_lb):
            blk = s.ring.pop(lb, None)
            if blk is not None:
                self.free.append(blk)
        self.win_lo_t[s.slot] = s.win_lo
        delta = s.round_pos[new_lo_round] - s.sys_len
        self._write_sys_keys(s, delta)
        return delta

    def _write_sys_keys(self, s, delta):
        cos, sin = self.model.rope(s.sys_pos + delta)
        idx = torch.arange(s.sys_len, device=self.device)
        blk = torch.tensor(s.sys_blocks, device=self.device)[idx // BS]
        off = idx % BS
        for f in range(self.nf):
            self.kc[f][blk, :, off] = apply_rope(s.sys_k_raw[f], cos, sin)

    def _swap_out(self, s):
        t0 = time.perf_counter()
        blocks = s.sys_blocks + list(s.ring.values())
        idx = torch.tensor(blocks, device=self.device)
        # One layer at a time: gathering all layers at once needs a GPU temporary as large as the game's KV.
        k = torch.empty((self.nf, len(blocks)) + self.kc.shape[2:], dtype=self.kc.dtype)
        v = torch.empty_like(k)
        for f in range(self.nf):
            k[f].copy_(self.kc[f][idx])
            v[f].copy_(self.vc[f][idx])
        s.swapped = dict(k=k, v=v, n_sys=len(s.sys_blocks), ring=list(s.ring.keys()))
        self.free.extend(blocks)
        s.sys_blocks, s.ring = [], {}
        self.stats["swaps"] += 1
        self.stats["t_swap"] = self.stats.get("t_swap", 0.0) + time.perf_counter() - t0

    def _swap_in(self, s):
        t0 = time.perf_counter()
        sw = s.swapped
        n = sw["k"].shape[1]
        blocks = [self._alloc() for _ in range(n)]
        idx = torch.tensor(blocks, device=self.device)
        for f in range(self.nf):
            self.kc[f][idx] = sw["k"][f].to(self.device)
            self.vc[f][idx] = sw["v"][f].to(self.device)
        s.sys_blocks = blocks[:sw["n_sys"]]
        s.ring = dict(zip(sw["ring"], blocks[sw["n_sys"]:]))
        row = torch.zeros(NSYSB + self.ring, dtype=torch.int32)
        row[:len(s.sys_blocks)] = torch.tensor(s.sys_blocks, dtype=torch.int32)
        for lb, blk in s.ring.items():
            row[NSYSB + lb % self.ring] = blk
        self.table[s.slot] = row.to(self.device)
        s.swapped = None
        self.stats["swaps_in"] = self.stats.get("swaps_in", 0) + 1
        self.stats["t_swap"] = self.stats.get("t_swap", 0.0) + time.perf_counter() - t0

    def _make_room(self, need, keep):
        """Swap out resident sessions (slots not in `keep`) until `need` blocks are free: idle sessions first (the one
        idle longest first), then the most recently started busy ones."""
        while len(self.free) < need:
            victims = [s for s in self.sessions.values() if s.swapped is None and s.sys_blocks and s.slot not in keep]
            if not victims:
                return False
            busy = lambda s: s.turn is not None or s.pending is not None
            self._swap_out(min(victims, key=lambda s: (busy(s), s.idle_since if not busy(s) else -s.started)))
        return True

    # ------------------------------------------------------------------ forward passes

    def _forward(self, sess, toks, poss, image_embeds):
        """Prefill: append token lists to sessions (batched). Returns (last hidden per session [n, d], k_raw per full
        layer for the concatenated tokens)."""
        m = self.model
        dev = self.device
        ids = torch.tensor([t for ts in toks for t in ts], device=dev)
        pos = torch.cat(poss, 1).to(dev)
        deepstack = img_idx = None
        if isinstance(image_embeds, tuple):  # Qwen3-VL: (merged features, DeepStack features)
            image_embeds, deepstack = image_embeds
            img_idx = torch.nonzero(ids == m.config.image_token_id).squeeze(1)
        x = m.embed(ids, image_embeds, m.config.image_token_id)
        cos, sin = m.rope(pos)
        lens = [len(t) for t in toks]
        cu = torch.tensor([0] + list(np.cumsum(lens)), device=dev)
        slots = torch.tensor([s.slot for s in sess], device=dev, dtype=torch.long)
        # KV write locations and attention tiles.
        wblk, woff, qidx, tg, t0, tn = [], [], [], [], [], []
        row = 0
        for s, n in zip(sess, lens):
            i = np.arange(s.length, s.length + n)
            blk = np.zeros(n, dtype=np.int64)
            off = np.zeros(n, dtype=np.int64)
            in_sys = i < s.sys_len
            if in_sys.any():
                blk[in_sys] = np.asarray(s.sys_blocks)[i[in_sys] // BS]
                off[in_sys] = i[in_sys] % BS
            rest = ~in_sys
            if rest.any():
                lb = (i[rest] - s.sys_len) // BS
                firsts = np.unique(lb)
                phys = {int(b): self._ring_block(s, s.sys_len + int(b) * BS) for b in firsts}
                blk[rest] = np.vectorize(phys.get)(lb)
                off[rest] = (i[rest] - s.sys_len) % BS
            wblk.append(blk)
            woff.append(off)
            qidx.append(i)
            starts = np.arange(0, n, 16)
            tg.append(np.full(len(starts), s.slot))
            t0.append(row + starts)
            tn.append(np.minimum(16, n - starts))
            row += n
        T = lambda v, dt=torch.int32: torch.from_numpy(np.concatenate(v)).to(dev, dt)
        wblk, woff, qidx = T(wblk, torch.long), T(woff, torch.long), T(qidx)
        tg, t0, tn = T(tg), T(t0), T(tn)
        k_raws = []
        fi = li = 0
        for index, layer in enumerate(m.layers):
            h = layer.input_layernorm(x)
            if layer.kind == "full_attention":
                attn = layer.self_attn
                q, k, v, k_raw, gate = attn.project(h, cos, sin)
                self.kc[fi][wblk, :, woff] = k
                self.vc[fi][wblk, :, woff] = v
                o = paged_attention(q, self.kc[fi], self.vc[fi], tg, t0, tn, qidx, self.table, self.sys_len_t,
                                    self.win_lo_t, NSYSB, self.ring, 16, self.prefill_splits)
                x = layer.finish(x, attn.output(o, gate))
                k_raws.append(k_raw)
                fi += 1
                if deepstack is not None:
                    x = m.deepstack_add(x, index, img_idx, deepstack)
            else:
                gdn = layer.linear_attn
                mixed = gdn.in_proj_qkv(h)
                z, b, a = gdn.in_proj_z(h), gdn.in_proj_b(h), gdn.in_proj_a(h)
                outs = []
                for j, s in enumerate(sess):
                    seg, new = gdn.conv(mixed[cu[j]:cu[j + 1]], self.conv[li, s.slot])
                    self.conv[li, s.slot] = new
                    outs.append(seg)
                q, k, v = gdn.split(torch.cat(outs))
                beta, g = gdn.gates(b, a)
                core, final = chunk_gated_delta_rule(q[None].contiguous(), k[None].contiguous(), v[None].contiguous(),
                                                     g[None].contiguous(), beta[None].contiguous(),
                                                     initial_state=self.state[li][slots].contiguous(),
                                                     output_final_state=True, use_qk_l2norm_in_kernel=True,
                                                     cu_seqlens=cu)
                self.state[li][slots] = final
                x = layer.finish(x, gdn.output(core[0], z))
                li += 1
        last = cu[1:] - 1
        for s, n in zip(sess, lens):
            s.length += n
        return m.norm(x[last]), k_raws, cu

    def _sample(self, h, temp):
        """Logits -> (token, its log-prob, top-k ids, top-k log-probs) at temperature `temp` (full distribution)."""
        logits = self.model.logits(h).float() / temp[:, None]
        logp = torch.log_softmax(logits, -1)
        top_v, top_i = logp.topk(TOPK, -1)
        u = torch.rand_like(logp).clamp_(min=1e-20)
        x = (logp - torch.log(-torch.log(u))).argmax(-1)
        return x, logp.gather(1, x[:, None])[:, 0], top_i, top_v

    def _decode_body(self, n):
        m = self.model
        tok = self.d_tokens[:n]
        slots = self.d_slots[:n]
        slots_l = slots.long()
        x = m.embed_tokens(tok)
        cos, sin = m.rope(self.d_pos[:, :n])
        wblk, woff = self.d_wblk[:n], self.d_woff[:n]
        fi = li = 0
        for layer in m.layers:
            h = layer.input_layernorm(x)
            if layer.kind == "full_attention":
                attn = layer.self_attn
                q, k, v, _, gate = attn.project(h, cos, sin)
                self.kc[fi][wblk, :, woff] = k
                self.vc[fi][wblk, :, woff] = v
                o = paged_attention(q, self.kc[fi], self.vc[fi], slots, self.d_q0[:n], self.d_nq[:n], self.d_qidx[:n],
                                    self.table, self.sys_len_t, self.win_lo_t, NSYSB, self.ring, 4, self.decode_splits)
                x = layer.finish(x, attn.output(o, gate))
                fi += 1
            else:
                gdn = layer.linear_attn
                mixed = gdn.in_proj_qkv(h)
                z, b, a = gdn.in_proj_z(h), gdn.in_proj_b(h), gdn.in_proj_a(h)
                win = torch.cat([self.conv[li][slots_l], mixed[:, None]], 1)
                w = gdn.conv1d.weight[:, 0].t().float()
                conv_out = F.silu((win.float() * w[None]).sum(1).to(mixed.dtype))
                self.conv[li].index_copy_(0, slots_l, win[:, 1:])
                q, k, v = gdn.split(conv_out)
                beta, g = gdn.gates(b, a)
                core = gdn_decode(q.contiguous(), k.contiguous(), v.contiguous(), g.contiguous(), beta.contiguous(),
                                  self.state[li], slots)
                x = layer.finish(x, gdn.output(core, z))
                li += 1
        return self._sample(m.norm(x), self.d_temp[:n])

    def _decode_run(self, n):
        bucket = next(b for b in BUCKETS if b >= n)
        if not self.use_graphs:
            return self._decode_body(bucket)
        g = self.graphs.get(bucket)
        if g is None:
            # Warm-up runs really execute: point them at the dummy slot so no session's state moves.
            inputs = (self.d_slots, self.d_qidx, self.d_wblk, self.d_woff)
            saved = [t.clone() for t in inputs]
            self.d_slots.fill_(self.dummy)
            for t in inputs[1:]:
                t.zero_()
            side = torch.cuda.Stream(self.device)
            side.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._decode_body(bucket)
            torch.cuda.current_stream(self.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=self.graph_pool):
                out = self._decode_body(bucket)
            for t, s in zip(inputs, saved):
                t.copy_(s)
            self.state[:, self.dummy] = 0
            g = self.graphs[bucket] = (graph, out)
        g[0].replay()
        return g[1]

    # ------------------------------------------------------------------ sessions and turns

    def _system_prefill(self, s, text):
        ids = self.chat.system(text)
        key = (text, self.version)
        s.sys_len = len(ids)
        s.sys_blocks = [self._alloc() for _ in range(math.ceil(len(ids) / BS))]
        self.table[s.slot, :len(s.sys_blocks)] = torch.tensor(s.sys_blocks, dtype=torch.int32, device=self.device)
        self.sys_len_t[s.slot] = s.sys_len
        self.win_lo_t[s.slot] = s.sys_len
        pos, nxt = positions(ids, self.chat.image_pad, (1, 1))
        s.sys_pos = pos.to(self.device)
        s.next_pos = nxt
        self.state[:, s.slot] = 0
        self.conv[:, s.slot] = 0
        cached = self.sys_cache.get(key)
        if cached is None:
            _, k_raws, _ = self._forward([s], [ids], [pos], None)
            idx = torch.tensor(s.sys_blocks, device=self.device)
            self.sys_cache = {key: dict(k=self.kc[:, idx].clone(), v=self.vc[:, idx].clone(), k_raw=k_raws,
                                        state=self.state[:, s.slot].clone(), conv=self.conv[:, s.slot].clone())}
            s.sys_k_raw = k_raws
        else:
            idx = torch.tensor(s.sys_blocks, device=self.device)
            self.kc[:, idx] = cached["k"]
            self.vc[:, idx] = cached["v"]
            self.state[:, s.slot] = cached["state"]
            self.conv[:, s.slot] = cached["conv"]
            s.sys_k_raw = cached["k_raw"]
            s.length = s.sys_len
        s.ids.extend(ids)
        s.sampled.extend([False] * len(ids))

    def _open(self, sid, system_text):
        slot = self.free_slots.pop()
        s = Session(sid=sid, slot=slot, sys_len=0, sys_k_raw=None, sys_pos=None, sys_blocks=[], length=0, next_pos=0,
                    started=time.time())
        self.sessions[sid] = s
        self._system_prefill(s, system_text)
        return s

    def _close(self, sid, write=True):
        s = self.sessions.pop(sid, None)
        if s is None:
            return None
        if s.turn is not None:
            s.turn.events.put(("error", "session closed during the turn"))
        if s.pending is not None:
            s.pending[3].put(("error", "session closed before the turn started"))
        record = self._record(s) if write else None
        if s.swapped is None:
            self.free.extend(s.sys_blocks + list(s.ring.values()))
        self.table[s.slot] = 0
        self.sys_len_t[s.slot] = 1
        self.win_lo_t[s.slot] = 1
        self.free_slots.append(s.slot)
        return record

    def _record(self, s, from_round=0):
        """Complete rounds only: a turn cut off by closing the session is dropped.

        With `from_round` > 0, only rounds from that one on (a block of a game still being played): ids, sampled and
        the per-sampled-token arrays start at that round, round_start stays in whole-stream indices.
        """
        n_rounds = len(s.forced)
        end = s.rounds[n_rounds] if n_rounds < len(s.rounds) else s.length
        start = 0 if from_round == 0 else s.rounds[from_round]
        s0 = sum(s.sampled[:start])
        sampled = torch.tensor(s.sampled[start:end], dtype=torch.bool)
        s1 = s0 + int(sampled.sum())
        return dict(
            ids=torch.tensor(s.ids[start:end], dtype=torch.int32), sampled=sampled,
            logp=torch.tensor(s.logp[s0:s1], dtype=torch.float32),
            topk_ids=torch.from_numpy(np.stack(s.topk_ids[s0:s1])) if s1 > s0 else torch.zeros(0, TOPK, dtype=torch.int32),
            topk_logp=(torch.from_numpy(np.stack(s.topk_logp[s0:s1])) if s1 > s0
                       else torch.zeros(0, TOPK, dtype=torch.float16)),
            versions=torch.tensor(s.versions[s0:s1], dtype=torch.int32),
            round_start=torch.tensor(s.rounds[from_round:n_rounds] + [end], dtype=torch.long),
            window=torch.tensor(s.window[from_round:n_rounds], dtype=torch.long),
            delta=torch.tensor(s.deltas[from_round:n_rounds], dtype=torch.long),
            forced=torch.tensor(s.forced[from_round:n_rounds], dtype=torch.bool),
            pngs=s.pngs[from_round:n_rounds], sys_len=s.sys_len, grid_hw=s.grid_hw, image_pad=self.chat.image_pad,
            window_rounds=self.window_rounds, from_round=from_round)

    def _start_turns(self):
        """Prefill the user messages of sessions that have one pending (batched, within the free KV blocks)."""
        ready = [s for s in self.sessions.values() if s.pending is not None and s.swapped is None]
        if not ready:
            return
        # Prefills pause every decoding game and have a large fixed cost, so while others decode, gather a batch.
        decoding = any(s.turn is not None for s in self.sessions.values())
        oldest = min(s.pending_since for s in ready)
        if decoding and len(ready) < self.prefill_batch and time.time() - oldest < self.prefill_wait:
            return
        batch, budget = [], 8192
        for s in sorted(ready, key=lambda s: s.started):
            context = s.pending[2].get("context_only")
            if batch and (budget <= 0 or context):
                break
            batch.append(s)
            if context:
                break
            budget -= len(s.pending[0][1])
        prepared = []
        for s in batch:
            (png, ids, pixels, grid), _, params, events = s.pending
            t = len(s.rounds)
            new_lo = max(s.lo_round, t - self.window_rounds)
            if self.window_tokens:
                reserve = 0 if params.get("context_only") else self.max_round_tokens
                while new_lo < t - 1 and s.length - s.rounds[new_lo] + len(ids) + reserve > self.window_tokens:
                    new_lo += 1
            s.grid_hw = (int(grid[0, 1]) // self.chat.merge, int(grid[0, 2]) // self.chat.merge)
            prepared.append((s, ids, pixels, grid, new_lo, png))
        # Take the longest prefix of the batch whose new blocks fit (swapping out other sessions if needed), keeping
        # one spare block per session for the decode steps that follow.
        fits, need = [], len(self.sessions)
        for p in prepared:
            need += self._blocks_needed(p[0], len(p[1]))
            if not self._make_room(need, keep={q[0].slot for q in prepared}):
                break
            fits.append(p)
        prepared = [p for p in fits if p[0].swapped is None]
        if not prepared:
            return
        toks, poss, pix, grids = [], [], [], []
        for s, ids, pixels, grid, new_lo, png in prepared:
            delta = self._evict(s, new_lo) if new_lo > s.lo_round else (s.deltas[-1] if s.deltas else 0)
            s.rounds.append(s.length)
            s.round_pos.append(s.next_pos)
            s.window.append(s.lo_round)
            s.deltas.append(delta)
            s.pngs.append(png)
            pos, s.next_pos = positions(ids, self.chat.image_pad, s.grid_hw, start=s.next_pos)
            toks.append(ids)
            poss.append(pos)
            pix.append(pixels)
            grids.append(grid)
        sess = [p[0] for p in prepared]
        emb = self.model.image_embeds(torch.cat(pix).to(self.device), torch.cat(grids).to(self.device))
        if sess[0].pending[2].get("context_only"):
            s = sess[0]
            ids, pos = toks[0], poss[0]
            # Keep the whole image in the first piece. Bound activations for a long historical reply.
            end_image = len(ids) - ids[::-1].index(self.chat.image_pad)
            stop = min(len(ids), max(end_image, 512))
            self._forward(sess, [ids[:stop]], [pos[:, :stop]], emb)
            for start in range(stop, len(ids), 512):
                self._forward(sess, [ids[start:start+512]], [pos[:, start:start+512]], None)
            events = s.pending[3]
            s.pending = None
            s.ids.extend(ids)
            s.sampled.extend([False] * len(ids))
            s.forced.append(False)
            s.idle_since = time.time()
            self.stats["prefills"] += 1
            events.put(("done", {"finish_reason": "context"}))
            return
        h, _, _ = self._forward(sess, toks, poss, emb)
        temp = torch.tensor([float(s.pending[2]["temperature"]) for s in sess], device=self.device)
        x, lp, ti, tv = self._sample(h, temp)
        x, lp, ti, tv = x.tolist(), lp.tolist(), ti.to(torch.int32).cpu().numpy(), tv.to(torch.float16).cpu().numpy()
        self.stats["prefills"] += len(sess)
        for j, (s, ids, *_rest) in enumerate(prepared):
            _, _, params, events = s.pending
            s.pending = None
            s.ids.extend(ids)
            s.sampled.extend([False] * len(ids))
            s.turn = Turn(events=events, max_think=params["max_think"], max_reply=params["max_reply"],
                          temperature=params["temperature"], prompt_tokens=s.length,
                          think=Detok(self.tok), reply=Detok(self.tok))
            self._on_sample(s, x[j], lp[j], ti[j], tv[j])

    def _on_sample(self, s, x, lp, ti, tv):
        t = s.turn
        s.logp.append(lp)
        s.topk_ids.append(ti)
        s.topk_logp.append(tv)
        s.versions.append(self.version)
        t.sampled += 1
        t.feed.append((x, True))
        im_end, nl = self.chat.im_end, self.chat.newline
        if t.phase == "think":
            t.think_count += 1
            if x == im_end:
                t.feed += [(n, False) for n in nl]
                t.closing, t.finish = True, "stop"
            elif x == self.chat.think_end:
                t.phase = "reply"
            else:
                t.think.push(x)
                if t.think_count >= t.max_think:
                    t.feed += [(f, False) for f in self.chat.forced_think_end]
                    t.phase, t.forced = "reply", True
        else:
            t.reply_count += 1
            if x == im_end:
                t.feed += [(n, False) for n in nl]
                t.closing, t.finish = True, "stop"
            elif t.reply_count >= t.max_reply:
                t.reply.push(x)
                t.feed += [(im_end, False)] + [(n, False) for n in nl]
                t.closing, t.finish = True, "reply_cap"
            else:
                t.reply.push(x)
        t.pending_flush += 1
        if t.pending_flush >= 8 or t.closing:
            self._flush(t)

    def _flush(self, t):
        t.pending_flush = 0
        r = t.think.flush()
        if r:
            t.events.put(("reasoning", r))
        c = t.reply.flush()
        if c:
            t.events.put(("content", c))

    def _finish_turn(self, s):
        t = s.turn
        self._flush(t)
        s.forced.append(t.forced)
        s.turn = None
        s.idle_since = time.time()
        t.events.put(("done", dict(finish_reason=t.finish, budget_forced=t.forced,
                                   usage=dict(prompt_tokens=t.prompt_tokens, completion_tokens=t.sampled,
                                              total_tokens=s.length, think_tokens=t.think_count))))

    def _decode_step(self):
        active = [s for s in self.sessions.values() if s.turn is not None and s.turn.feed and s.swapped is None]
        if not active:
            return False
        active = sorted(active, key=lambda s: s.started)[:self.max_slot_batch]
        while True:
            need = sum(1 for s in active if s.length >= s.sys_len and (s.length - s.sys_len) % BS == 0
                       and (s.length - s.sys_len) // BS not in s.ring)
            if self._make_room(need, keep={s.slot for s in active}):
                break
            if len(active) == 1:
                return False
            # Preempt: park the most recently started decoding session mid-turn so the others can continue
            # (otherwise sessions that all need a new block wait on each other forever). _resume_swapped brings it back.
            self._swap_out(active.pop())
        active = [s for s in active if s.swapped is None]
        n = len(active)
        bucket = next(b for b in BUCKETS if b >= n)
        toks = np.zeros(bucket, dtype=np.int64)
        pos = np.zeros(bucket, dtype=np.int64)
        slots = np.full(bucket, self.dummy, dtype=np.int32)
        qidx = np.zeros(bucket, dtype=np.int32)
        wblk = np.zeros(bucket, dtype=np.int64)
        woff = np.zeros(bucket, dtype=np.int64)
        temp = np.ones(bucket, dtype=np.float32)
        fed = []
        for j, s in enumerate(active):
            tok, sampled = s.turn.feed.pop(0)
            i = s.length
            toks[j], pos[j], slots[j], qidx[j] = tok, s.next_pos, s.slot, i
            wblk[j], woff[j] = self._ring_block(s, i), (i - s.sys_len) % BS
            temp[j] = s.turn.temperature
            fed.append((tok, sampled))
        dev = self.device
        self.d_tokens[:bucket].copy_(torch.from_numpy(toks), non_blocking=True)
        self.d_pos[:, :bucket].copy_(torch.from_numpy(pos)[None].expand(3, -1), non_blocking=True)
        self.d_slots[:bucket].copy_(torch.from_numpy(slots), non_blocking=True)
        self.d_qidx[:bucket].copy_(torch.from_numpy(qidx), non_blocking=True)
        self.d_wblk[:bucket].copy_(torch.from_numpy(wblk), non_blocking=True)
        self.d_woff[:bucket].copy_(torch.from_numpy(woff), non_blocking=True)
        self.d_temp[:bucket].copy_(torch.from_numpy(temp), non_blocking=True)
        g0 = time.perf_counter()
        x, lp, ti, tv = self._decode_run(n)
        x, lp = x[:n].tolist(), lp[:n].tolist()
        ti, tv = ti[:n].to(torch.int32).cpu().numpy(), tv[:n].to(torch.float16).cpu().numpy()
        self.state[:, self.dummy] = 0
        self.stats["t_gpu"] = self.stats.get("t_gpu", 0.0) + time.perf_counter() - g0
        self.stats["steps"] += 1
        self.stats["batch_sum"] = self.stats.get("batch_sum", 0) + n
        for j, s in enumerate(active):
            tok, sampled = fed[j]
            s.ids.append(tok)
            s.sampled.append(sampled)
            s.length += 1
            s.next_pos += 1
            if sampled:
                self.stats["generated"] += 1
            t = s.turn
            if t.feed:
                continue
            if t.closing:
                self._finish_turn(s)
            else:
                self._on_sample(s, x[j], lp[j], ti[j], tv[j])
        return True

    # ------------------------------------------------------------------ commands from the HTTP threads

    def submit(self, sid, messages, params):
        """Queue a turn (called from request threads, which also do the CPU-side tokenizing and image processing)."""
        events = queue.Queue()
        try:
            text, png = parse_user(messages[-1])
            ids, pixels, grid = self.chat.user(text, png)
            if messages[-1].get("pickaxe_prefill") is True:
                from .pickaxe_prefill import IDEA
                ids.extend(self.chat.encode(IDEA))
            prepared = png, ids, pixels, grid
        except (KeyError, ValueError, IndexError, OSError) as exc:
            events.put(("error", f"bad request: {exc}"))
            return events
        self.inbox.put(("turn", sid, messages, params, events, prepared))
        return events

    def close_session(self, sid, write=True):
        """Close a session; returns its record (also saved to `<sid>/rollout.pt` when `sid` is a directory)."""
        done = queue.Queue()
        self.inbox.put(("close", sid, write, done))
        return done.get()

    def block_record(self, sid, from_round):
        """The record of an open session's complete rounds from `from_round` on (None if there is no such session)."""
        done = queue.Queue()
        self.inbox.put(("record", sid, from_round, done))
        return done.get()

    def load_weights(self, path, version):
        done = queue.Queue()
        self.inbox.put(("weights", path, version, done))
        return done.get()

    def _handle(self, cmd):
        kind = cmd[0]
        if kind == "turn":
            _, sid, messages, params, events, prepared = cmd
            s = self.sessions.get(sid)
            if s is None:
                if len(messages) != 2 or messages[0].get("role") != "system":
                    events.put(("error", "a new session must start with [system, user]"))
                    return
                if not self.free_slots or len(self.free) < self.spare_blocks + 2 * len(self.sessions):
                    self.waiting.append(cmd)
                    return
                s = self._open(sid, messages[0]["content"])
            elif s.turn is not None or s.pending is not None:
                events.put(("error", "the session already has a turn in progress"))
                return
            # A client retrying after a lost connection must not add the same turn twice.
            if params.get("turn") is not None and params["turn"] != s.submitted:
                events.put(("error", f"turn {params['turn']} already submitted (session at turn {s.submitted})"))
                return
            s.submitted += 1
            s.pending = (prepared, None, params, events)
            s.pending_since = time.time()
        elif kind == "close":
            _, sid, write, done = cmd
            record = self._close(sid)
            if record is not None and write and Path(sid).is_dir():
                threading.Thread(target=save_record, args=(record, Path(sid) / "rollout.pt"), daemon=True).start()
            done.put(record)
        elif kind == "record":
            _, sid, from_round, done = cmd
            s = self.sessions.get(sid)
            done.put(None if s is None else self._record(s, from_round))
        elif kind == "weights":
            _, path, version, done = cmd
            try:
                self._load_weights(path)
                self.version = version
                self.sys_cache = {}
                done.put(True)
            except Exception as exc:  # noqa: BLE001 - reported to the trainer
                done.put(f"{type(exc).__name__}: {exc}")

    def _load_weights(self, path):
        params = dict(self.model.named_parameters())
        with safe_open(path, framework="pt", device=str(self.device)) as f:
            for name in f.keys():
                params[name].data.copy_(f.get_tensor(name))

    def _busy_slots(self):
        return {s.slot for s in self.sessions.values()
                if s.swapped is None and (s.turn is not None or s.pending is not None)}

    def _admit_waiting(self):
        still = []
        for cmd in self.waiting:
            need = self.spare_blocks + 2 * len(self.sessions)
            if self.free_slots and self._make_room(need, keep=self._busy_slots()):
                self._handle(cmd)
            else:
                still.append(cmd)
        self.waiting = still

    def _resume_swapped(self):
        """Bring back swapped-out sessions that have work (a turn waiting or one preempted mid-way; oldest request
        first), parking idle sessions to make room; without the parking, idle residents could keep them out forever."""
        waiting = sorted((s for s in self.sessions.values()
                          if s.swapped is not None and (s.pending is not None or s.turn is not None)),
                         key=lambda s: s.pending_since)
        for s in waiting:
            n = s.swapped["k"].shape[1]
            if not self._make_room(n + self.spare_blocks + 2 * len(self.sessions), keep=self._busy_slots()):
                break
            self._swap_in(s)

    def run(self):
        torch.cuda.set_device(self.device)
        with torch.inference_mode():
            while True:
                busy = any(s.turn is not None or s.pending is not None for s in self.sessions.values())
                try:
                    cmd = self.inbox.get(timeout=None if not busy and not self.waiting else 0)
                    self._handle(cmd)
                    while True:
                        self._handle(self.inbox.get_nowait())
                except queue.Empty:
                    pass
                try:
                    self._resume_swapped()
                    self._admit_waiting()
                    t0 = time.perf_counter()
                    self._start_turns()
                    t1 = time.perf_counter()
                    stepped = self._decode_step()
                    t2 = time.perf_counter()
                    self.stats["t_prefill"] = self.stats.get("t_prefill", 0.0) + t1 - t0
                    self.stats["t_decode"] = self.stats.get("t_decode", 0.0) + t2 - t1
                    if not stepped and self.waiting:
                        time.sleep(0.01)
                except Exception as exc:  # noqa: BLE001 - fail the affected turns, keep serving
                    import traceback
                    traceback.print_exc()
                    for s in list(self.sessions.values()):
                        if s.turn is not None or s.pending is not None:
                            ev = s.turn.events if s.turn is not None else s.pending[3]
                            ev.put(("error", f"engine error: {type(exc).__name__}: {exc}"))
                            self._close(s.sid, write=False)

    def start(self):
        thread = threading.Thread(target=self.run, daemon=True)
        thread.start()
        return thread


def load_model(model_dir, device):
    """Qwen3.5 or Qwen3-VL, by the checkpoint's model_type."""
    model_type = json.loads((Path(model_dir) / "config.json").read_text())["model_type"]
    if model_type == "qwen3_vl":
        return Qwen3VL.load(model_dir, device)
    return Qwen35.load(model_dir, device)


def save_record(record, path):
    """Write atomically, so a reader never sees a partial file."""
    tmp = path.with_suffix(".tmp")
    torch.save(record, tmp)
    tmp.replace(path)


def parse_user(message):
    """OpenAI-style user message with one text part and one image data URL -> (text, png bytes)."""
    if message.get("role") != "user":
        raise ValueError("the last message must be a user message")
    text, png = "", None
    for part in message["content"]:
        if part.get("type") == "text":
            text += part["text"]
        elif part.get("type") == "image_url":
            png = base64.b64decode(part["image_url"]["url"].split(",", 1)[1])
    if png is None:
        raise ValueError("the user message needs an image")
    return text, png
