"""Qwen3.5 weights and the per-layer pieces that the engine and the trainer both call.

Parameter names match the Hugging Face checkpoint (minus the `model.language_model.` / `model.` prefixes), so the
checkpoint loads directly and the trainer can ship its state dict to the engines as is.
"""
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel


class RMSNorm(nn.Module):
    """Zero-centred weight: the scale is 1 + weight."""

    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * (1.0 + self.weight.float())).type_as(x)


class GatedRMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x, gate):
        dtype = x.dtype
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        y = self.weight * y.to(dtype)
        return (y * F.silu(gate.float())).to(dtype)


def apply_rope(x, cos, sin):
    """Rotate the first `cos.shape[-1]` dims of x [T, heads, head_dim]; cos/sin are float32 [T, rot]."""
    rot = cos.shape[-1]
    xr = x[..., :rot].float()
    x1, x2 = xr.chunk(2, -1)
    out = xr * cos[:, None] + torch.cat((-x2, x1), -1) * sin[:, None]
    return torch.cat((out.to(x.dtype), x[..., rot:]), -1)


class FullAttention(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim
        d = tc.hidden_size
        self.q_proj = nn.Linear(d, self.heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(d, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, tc.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, tc.rms_norm_eps)

    def project(self, x, cos, sin):
        """x [T, d] -> rotated q [T, H, hd], rotated k and v [T, KVH, hd], unrotated k, output gate [T, H*hd]."""
        t = x.shape[0]
        q, gate = self.q_proj(x).view(t, self.heads, 2 * self.head_dim).chunk(2, -1)
        q = apply_rope(self.q_norm(q), cos, sin)
        k_raw = self.k_norm(self.k_proj(x).view(t, self.kv_heads, self.head_dim))
        k = apply_rope(k_raw, cos, sin)
        v = self.v_proj(x).view(t, self.kv_heads, self.head_dim)
        return q, k, v, k_raw, gate.reshape(t, -1)

    def output(self, o, gate):
        return self.o_proj(o.reshape(o.shape[0], -1) * torch.sigmoid(gate))


class GatedDeltaNet(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.heads, self.k_dim, self.v_dim = tc.linear_num_value_heads, tc.linear_key_head_dim, tc.linear_value_head_dim
        assert tc.linear_num_key_heads == self.heads
        d = tc.hidden_size
        self.key_size = self.heads * self.k_dim
        self.value_size = self.heads * self.v_dim
        self.conv_dim = 2 * self.key_size + self.value_size
        self.conv_kernel = tc.linear_conv_kernel_dim
        self.in_proj_qkv = nn.Linear(d, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(d, self.value_size, bias=False)
        self.in_proj_b = nn.Linear(d, self.heads, bias=False)
        self.in_proj_a = nn.Linear(d, self.heads, bias=False)
        self.conv1d = nn.Conv1d(self.conv_dim, self.conv_dim, self.conv_kernel, groups=self.conv_dim, bias=False,
                                padding=self.conv_kernel - 1)
        self.dt_bias = nn.Parameter(torch.ones(self.heads))
        self.A_log = nn.Parameter(torch.zeros(self.heads))
        self.norm = GatedRMSNorm(self.v_dim, tc.rms_norm_eps)
        self.out_proj = nn.Linear(self.value_size, d, bias=False)

    def conv(self, mixed, state):
        """Causal depthwise conv + SiLU. mixed [T, C]; state [kernel-1, C] holds the previous inputs."""
        full = torch.cat([state.to(mixed.dtype), mixed], 0)
        out = F.conv1d(full.t()[None], self.conv1d.weight, groups=self.conv_dim)[0].t()
        return F.silu(out), full[-(self.conv_kernel - 1):]

    def split(self, mixed):
        t = mixed.shape[0]
        q, k, v = mixed.split([self.key_size, self.key_size, self.value_size], -1)
        return (q.reshape(t, self.heads, self.k_dim), k.reshape(t, self.heads, self.k_dim),
                v.reshape(t, self.heads, self.v_dim))

    def gates(self, b, a):
        """beta (bf16) and the log-space decay g (float32)."""
        return b.sigmoid(), -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

    def output(self, core, z):
        t = core.shape[0]
        y = self.norm(core.reshape(-1, self.v_dim), z.reshape(-1, self.v_dim))
        return self.out_proj(y.reshape(t, -1))


class MLP(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.gate_proj = nn.Linear(tc.hidden_size, tc.intermediate_size, bias=False)
        self.up_proj = nn.Linear(tc.hidden_size, tc.intermediate_size, bias=False)
        self.down_proj = nn.Linear(tc.intermediate_size, tc.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, tc, index):
        super().__init__()
        self.kind = tc.layer_types[index]
        if self.kind == "linear_attention":
            self.linear_attn = GatedDeltaNet(tc)
        else:
            self.self_attn = FullAttention(tc)
        self.mlp = MLP(tc)
        self.input_layernorm = RMSNorm(tc.hidden_size, tc.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(tc.hidden_size, tc.rms_norm_eps)

    def finish(self, residual, mixer_out):
        """Residual add after the token mixer, then the MLP block."""
        h = residual + mixer_out
        return h + self.mlp(self.post_attention_layernorm(h))


class Qwen35(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        tc = self.tc = config.text_config
        config.vision_config._attn_implementation = "sdpa"
        self.visual = Qwen3_5VisionModel._from_config(config.vision_config)
        self.embed_tokens = nn.Embedding(tc.vocab_size, tc.hidden_size)
        self.layers = nn.ModuleList([Layer(tc, i) for i in range(tc.num_hidden_layers)])
        self.norm = RMSNorm(tc.hidden_size, tc.rms_norm_eps)
        rp = tc.rope_parameters
        rot = int(tc.head_dim * rp.get("partial_rotary_factor", 1.0))
        inv_freq = 1.0 / (rp["rope_theta"] ** (torch.arange(0, rot, 2, dtype=torch.float) / rot))
        self.register_buffer("inv_freq", inv_freq.double(), persistent=False)
        self.mrope_section = rp.get("mrope_section", [11, 11, 10])
        self.full_layers = [i for i, layer in enumerate(self.layers) if layer.kind == "full_attention"]
        self.linear_layers = [i for i, layer in enumerate(self.layers) if layer.kind == "linear_attention"]

    @property
    def device(self):
        return self.embed_tokens.weight.device

    def rope(self, pos3):
        """int64 positions [3, T] (time, height, width) -> float32 cos, sin [T, rot].

        Angles are formed in float64 and reduced mod 2*pi: absolute positions grow to millions over a long
        episode, where float32 angles would lose all precision.
        """
        f = pos3.to(self.inv_freq.device, torch.float64)[..., None] * self.inv_freq
        thw = f[0].clone()
        s = self.mrope_section
        thw[..., 1:s[1] * 3:3] = f[1, ..., 1:s[1] * 3:3]
        thw[..., 2:s[2] * 3:3] = f[2, ..., 2:s[2] * 3:3]
        thw = torch.remainder(thw, 2 * math.pi)
        emb = torch.cat((thw, thw), -1)
        return emb.cos().float(), emb.sin().float()

    def image_embeds(self, pixel_values, grid_thw, grad_ckpt=False):
        """Vision tower + merger: [n_patches, 1536] -> [n_patches / 4, hidden].

        Every frame of a game has the same grid, so attention runs batched over images (Hugging Face loops over them).
        """
        v = self.visual
        grid_thw = grid_thw.to(self.device)
        if not bool((grid_thw == grid_thw[:1]).all()):
            return v(pixel_values.to(v.dtype), grid_thw=grid_thw).pooler_output
        n_img = grid_thw.shape[0]
        pos_emb, cos, sin = self._vision_tables(tuple(grid_thw[0].tolist()))
        x = v.patch_embed(pixel_values.to(self.device, v.dtype))
        x = x + pos_emb.repeat(n_img, 1).to(x.dtype)
        per = pos_emb.shape[0]
        for blk in v.blocks:
            if grad_ckpt and torch.is_grad_enabled():
                x = checkpoint(_vision_block, blk, x, cos, sin, n_img, per, use_reentrant=False)
            else:
                x = _vision_block(blk, x, cos, sin, n_img, per)
        return v.merger(x)

    def _vision_tables(self, grid):
        """Learned position embeddings and rotary tables for one image of `grid` (t, h, w), cached."""
        cache = self.__dict__.setdefault("_vision_cache", {})
        if grid not in cache:
            from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids
            v = self.visual
            g = torch.tensor([grid], device=self.device)
            with torch.no_grad():
                idx, w = get_vision_interpolation_indices_and_weights(
                    g, num_grid_per_side=v.num_grid_per_side, mode=v.interpolation_mode,
                    align_corners=v.interpolation_align_corners, spatial_merge_size=v.config.spatial_merge_size,
                    kwargs={})
                pos_ids = get_vision_position_ids(g, v.spatial_merge_size, kwargs={})
                cos, sin = v.rotary_pos_emb(torch.empty(0, device=self.device), pos_ids)
            cache[grid] = (idx, w, cos.float(), sin.float())
        idx, w, cos, sin = cache[grid]
        pos_emb = (self.visual.pos_embed(idx) * w[:, :, None]).sum(1)
        return pos_emb, cos, sin

    def embed(self, ids, image_embeds=None, image_token_id=None):
        x = self.embed_tokens(ids)
        if image_embeds is not None:
            mask = ids == image_token_id
            x = x.masked_scatter(mask[:, None], image_embeds.to(x.dtype))
        return x

    def logits(self, h):
        return F.linear(h, self.embed_tokens.weight)

    @classmethod
    def load(cls, model_dir, device="cuda", dtype=torch.bfloat16):
        model_dir = Path(model_dir)
        config = AutoConfig.from_pretrained(model_dir)
        with torch.device("meta"):
            model = cls(config)
        model = model.to_empty(device=device)
        # to_empty leaves buffers uninitialised; rebuild the rotary frequency tables.
        tc = config.text_config
        rot = model.inv_freq.numel() * 2
        model.inv_freq.copy_((1.0 / (tc.rope_parameters["rope_theta"] ** (
            torch.arange(0, rot, 2, dtype=torch.float) / rot))).double())
        model.visual.rotary_pos_emb.__init__(config.vision_config)
        model.visual.rotary_pos_emb.to(device)
        index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        state = {}
        for file in sorted(set(index.values())):
            with safe_open(model_dir / file, framework="pt", device=str(device)) as f:
                for key in f.keys():
                    name = checkpoint_name(key)
                    if name is not None:
                        state[name] = f.get_tensor(key)
        missing, unexpected = model.load_state_dict(state, strict=False)
        missing = [m for m in missing if not m.endswith("inv_freq")]
        if missing or unexpected:
            raise RuntimeError(f"checkpoint mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
        # Parameters only: the rotary buffers stay float64 (text) and float32 (vision). The trainer keeps its own
        # float32 master copy, so engine and trainer run the same bf16 computation.
        for p in model.parameters():
            p.data = p.data.to(dtype)
        return model


def _vision_block(blk, x, cos, sin, n_img, per):
    """One vision transformer block with attention batched over equally sized images. x [n_img * per, dim]."""
    attn = blk.attn
    h = blk.norm1(x)
    qkv = attn.qkv(h).view(n_img, per, 3, attn.num_heads, -1)
    q, k, v = qkv.unbind(2)
    c, s = cos[None, :, None], sin[None, :, None]
    q = (q.float() * c + _rotate_half(q.float()) * s).to(v.dtype)
    k = (k.float() * c + _rotate_half(k.float()) * s).to(v.dtype)
    o = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=attn.scaling)
    x = x + attn.proj(o.transpose(1, 2).reshape(n_img * per, -1))
    return x + blk.mlp(blk.norm2(x))


def _rotate_half(x):
    x1, x2 = x.chunk(2, -1)
    return torch.cat((-x2, x1), -1)


def checkpoint_name(key):
    if key.startswith("mtp."):
        return None
    if key.startswith("model.language_model."):
        return key[len("model.language_model."):]
    if key.startswith("model.visual."):
        return "visual." + key[len("model.visual."):]
    if key == "lm_head.weight":
        return None
    raise KeyError(key)
