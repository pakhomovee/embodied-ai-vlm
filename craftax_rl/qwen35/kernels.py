"""Triton kernels for the rollout engine: paged windowed attention and single-token Gated DeltaNet decoding.

Paged KV layout (per full-attention layer): cache [num_blocks, kv_heads, BS, head_dim]. Each game owns a row of the
block table: entries [0, NSYSB) hold its system prompt, entries [NSYSB, NSYSB + RING) form a ring over the rest of its
stream (stream index i >= sys_len lives in ring slot ((i - sys_len) // BS) % RING). A game sees its system prompt plus
stream indices [win_lo, query index]; blocks wholly below win_lo have been freed.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attn_kernel(Q, OP, MP, LP, KC, VC, TILE_GAME, TILE_Q0, TILE_NQ, Q_IDX, TABLE, SYS_LEN, WIN_LO,
                       sm_scale, n_q_total, stride_table,
                       H: tl.constexpr, KVH: tl.constexpr, D: tl.constexpr, BS: tl.constexpr,
                       NSYSB: tl.constexpr, RING: tl.constexpr, BLOCK_Q: tl.constexpr, NS: tl.constexpr):
    tile = tl.program_id(0)
    kvh = tl.program_id(1)
    split = tl.program_id(2)
    G: tl.constexpr = H // KVH
    M: tl.constexpr = BLOCK_Q * G
    game = tl.load(TILE_GAME + tile)
    q0 = tl.load(TILE_Q0 + tile)
    nq = tl.load(TILE_NQ + tile)
    rows = tl.arange(0, M)
    qt = rows // G
    qh = kvh * G + rows % G
    row_ok = qt < nq
    dd = tl.arange(0, D)
    qrow = q0 + qt
    q = tl.load(Q + (qrow[:, None] * H + qh[:, None]) * D + dd[None, :], mask=row_ok[:, None], other=0.0)
    q_idx = tl.load(Q_IDX + qrow, mask=row_ok, other=-1)
    q_max = tl.max(q_idx, 0)
    S = tl.load(SYS_LEN + game)
    lo = tl.load(WIN_LO + game)
    n_sys = tl.cdiv(S, BS)
    bw0 = (lo - S) // BS
    n_win = tl.where(q_max >= S, (q_max - S) // BS + 1 - bw0, 0)
    n_win = tl.maximum(n_win, 0)
    total = n_sys + n_win
    per = tl.cdiv(total, NS)
    t0 = split * per
    t1 = tl.minimum(t0 + per, total)
    m_i = tl.full([M], float("-inf"), tl.float32)
    l_i = tl.zeros([M], tl.float32)
    acc = tl.zeros([M, D], tl.float32)
    offs = tl.arange(0, BS)
    tbl = TABLE + game.to(tl.int64) * stride_table
    for t in range(t0, t1):
        if t < n_sys:
            blk = tl.load(tbl + t)
            tok = t * BS + offs
            ok = tok < S
        else:
            lb = bw0 + (t - n_sys)
            blk = tl.load(tbl + NSYSB + lb % RING)
            tok = S + lb * BS + offs
            ok = tok >= lo
        base = (blk.to(tl.int64) * KVH + kvh) * BS * D
        k = tl.load(KC + base + offs[:, None] * D + dd[None, :], mask=ok[:, None], other=0.0)
        s = tl.dot(q, tl.trans(k)) * sm_scale
        s = tl.where(ok[None, :] & (tok[None, :] <= q_idx[:, None]), s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(VC + base + offs[:, None] * D + dd[None, :], mask=ok[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    out_row = split * n_q_total + qrow
    tl.store(OP + (out_row[:, None] * H + qh[:, None]) * D + dd[None, :], acc, mask=row_ok[:, None])
    tl.store(MP + out_row * H + qh, m_i, mask=row_ok)
    tl.store(LP + out_row * H + qh, l_i, mask=row_ok)


@triton.jit
def _combine_kernel(OP, MP, LP, O, n_rows, D: tl.constexpr, NS: tl.constexpr):
    row = tl.program_id(0)
    dd = tl.arange(0, D)
    s_idx = tl.arange(0, NS)
    ms = tl.load(MP + s_idx * n_rows + row)
    ls = tl.load(LP + s_idx * n_rows + row)
    m = tl.max(ms, 0)
    w = tl.where(ms == float("-inf"), 0.0, tl.exp(ms - m))
    denom = tl.sum(w * ls, 0)
    acc = tl.load(OP + (s_idx[:, None] * n_rows + row) * D + dd[None, :])
    out = tl.sum(acc * w[:, None], 0) / denom
    tl.store(O + row * D + dd, out.to(O.dtype.element_ty))


def paged_attention(q, k_cache, v_cache, tile_game, tile_q0, tile_nq, q_idx, table, sys_len, win_lo,
                    nsysb, ring, block_q, splits, scratch=None):
    """q [Nq, H, D] -> o [Nq, H, D]. Tiles of up to `block_q` queries each belong to one game (slot)."""
    nq, h, d = q.shape
    kvh, bs = k_cache.shape[1], k_cache.shape[2]
    n_tiles = tile_game.shape[0]
    if scratch is None:
        op = torch.empty(splits, nq, h, d, device=q.device, dtype=torch.float32)
        mp = torch.empty(splits, nq, h, device=q.device, dtype=torch.float32)
        lp = torch.empty(splits, nq, h, device=q.device, dtype=torch.float32)
    else:
        op, mp, lp = scratch
    _paged_attn_kernel[(n_tiles, kvh, splits)](
        q, op, mp, lp, k_cache, v_cache, tile_game, tile_q0, tile_nq, q_idx, table, sys_len, win_lo,
        d ** -0.5, nq, table.stride(0), H=h, KVH=kvh, D=d, BS=bs, NSYSB=nsysb, RING=ring, BLOCK_Q=block_q, NS=splits,
        num_warps=4, num_stages=2 if block_q * (h // kvh) <= 16 else 1)
    o = torch.empty_like(q)
    _combine_kernel[(nq * h,)](op, mp, lp, o, nq * h, D=d, NS=splits, num_warps=4)
    return o


@triton.jit
def _gdn_decode_kernel(Qp, Kp, Vp, Gp, Bp, O, STATE, SLOT, scale,
                       HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BV: tl.constexpr):
    i_v = tl.program_id(0)
    i_nh = tl.program_id(1)
    n = i_nh // HV
    h = i_nh % HV
    slot = tl.load(SLOT + n).to(tl.int64)
    ok_ = tl.arange(0, K)
    ov = i_v * BV + tl.arange(0, BV)
    q = tl.load(Qp + (n * HV + h) * K + ok_).to(tl.float32)
    k = tl.load(Kp + (n * HV + h) * K + ok_).to(tl.float32)
    v = tl.load(Vp + (n * HV + h) * V + ov).to(tl.float32)
    q = q / tl.sqrt(tl.sum(q * q) + 1e-6) * scale
    k = k / tl.sqrt(tl.sum(k * k) + 1e-6)
    g = tl.load(Gp + n * HV + h).to(tl.float32)
    beta = tl.load(Bp + n * HV + h).to(tl.float32)
    p_h = STATE + ((slot * HV + h) * K + ok_[:, None]) * V + ov[None, :]
    hst = tl.load(p_h) * tl.exp(g)
    v = (v - tl.sum(hst * k[:, None], 0)) * beta
    hst += k[:, None] * v[None, :]
    o = tl.sum(hst * q[:, None], 0)
    tl.store(p_h, hst)
    tl.store(O + (n * HV + h) * V + ov, o.to(O.dtype.element_ty))


def gdn_decode(q, k, v, g, beta, state, slots):
    """One token per game. q, k [B, H, K]; v [B, H, V]; g (float32), beta [B, H]; state pool [slots, H, K, V] float32,
    updated in place at rows `slots`. Returns o [B, H, V]."""
    b, hv, kd = q.shape
    vd = v.shape[-1]
    o = torch.empty_like(v)
    bv = 32
    _gdn_decode_kernel[(vd // bv, b * hv)](q, k, v, g, beta, o, state, slots, kd ** -0.5, HV=hv, K=kd, V=vd, BV=bv,
                                           num_warps=4)
    return o
