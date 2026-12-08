"""Qwen3-VL weights and the per-layer pieces that the engine and the trainer both call.

Differences from Qwen3.5 (qwen35/model.py): every decoder layer is plain causal attention (no Gated DeltaNet, no output
gate), RMSNorm scales by its weight (not 1 + weight), rotary covers the whole head, the output layer is not tied to the
embedding, and DeepStack adds features from vision layers 8/16/24 to the image tokens' hidden states after decoder
layers 0/1/2.

Parameter names match the Hugging Face checkpoint minus the `model.language_model.` / `model.` prefixes, so the trainer
can ship its state dict to the engines as is. The chat format and the M-RoPE positions are the same as Qwen3.5's
(qwen35/tokens.py).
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
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

from ..qwen35.model import _vision_block, apply_rope


class RMSNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * y.to(x.dtype)


class Attention(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim
        d = tc.hidden_size
        self.q_proj = nn.Linear(d, self.heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, d, bias=False)
        self.q_norm = RMSNorm(self.head_dim, tc.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, tc.rms_norm_eps)

    def project(self, x, cos, sin):
        """x [T, d] -> rotated q [T, H, hd], rotated k and v [T, KVH, hd], unrotated k, and None (Qwen3.5's output
        gate; Qwen3-VL has none, so the engine and trainer call both models the same way)."""
        t = x.shape[0]
        q = apply_rope(self.q_norm(self.q_proj(x).view(t, self.heads, self.head_dim)), cos, sin)
        k_raw = self.k_norm(self.k_proj(x).view(t, self.kv_heads, self.head_dim))
        k = apply_rope(k_raw, cos, sin)
        v = self.v_proj(x).view(t, self.kv_heads, self.head_dim)
        return q, k, v, k_raw, None

    def output(self, o, gate=None):
        return self.o_proj(o.reshape(o.shape[0], -1))


class MLP(nn.Module):
    def __init__(self, tc):
        super().__init__()
        self.gate_proj = nn.Linear(tc.hidden_size, tc.intermediate_size, bias=False)
        self.up_proj = nn.Linear(tc.hidden_size, tc.intermediate_size, bias=False)
        self.down_proj = nn.Linear(tc.intermediate_size, tc.hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    kind = "full_attention"

    def __init__(self, tc):
        super().__init__()
        self.self_attn = Attention(tc)
        self.mlp = MLP(tc)
        self.input_layernorm = RMSNorm(tc.hidden_size, tc.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(tc.hidden_size, tc.rms_norm_eps)

    def finish(self, residual, attn_out):
        """Residual add after attention, then the MLP block."""
        h = residual + attn_out
        return h + self.mlp(self.post_attention_layernorm(h))


class Qwen3VL(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        tc = self.tc = config.text_config
        config.vision_config._attn_implementation = "sdpa"
        self.visual = Qwen3VLVisionModel._from_config(config.vision_config)
        self.embed_tokens = nn.Embedding(tc.vocab_size, tc.hidden_size)
        self.layers = nn.ModuleList([Layer(tc) for _ in range(tc.num_hidden_layers)])
        self.norm = RMSNorm(tc.hidden_size, tc.rms_norm_eps)
        self.lm_head = nn.Linear(tc.hidden_size, tc.vocab_size, bias=False)
        rp = tc.rope_parameters
        self.register_buffer("inv_freq", _inv_freq(rp["rope_theta"], tc.head_dim), persistent=False)
        self.mrope_section = rp.get("mrope_section", [24, 20, 20])
        self.n_deepstack = len(config.vision_config.deepstack_visual_indexes)
        self.full_layers = list(range(tc.num_hidden_layers))
        self.linear_layers = []

    @property
    def device(self):
        return self.embed_tokens.weight.device

    def rope(self, pos3):
        """int64 positions [3, T] (time, height, width) -> float32 cos, sin [T, head_dim].

        Interleaved M-RoPE: frequency i uses the height position when i % 3 == 1 (i < 3 * sections[1]), the width
        position when i % 3 == 2 (i < 3 * sections[2]), else the time position. Angles are formed in float64 and
        reduced mod 2*pi, because absolute positions grow to millions over a long episode.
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
        """Vision tower: [n_patches, 1536] -> (merged [n_patches / 4, hidden], DeepStack features: list of the same).

        Every frame of a game has the same grid, so attention runs batched over images (Hugging Face loops over them).
        """
        v = self.visual
        grid_thw = grid_thw.to(self.device)
        if not bool((grid_thw == grid_thw[:1]).all()):
            out = v(pixel_values.to(v.dtype), grid_thw=grid_thw)
            return out.pooler_output, list(out.deepstack_features)
        n_img = grid_thw.shape[0]
        pos_emb, cos, sin = self._vision_tables(tuple(grid_thw[0].tolist()))
        x = v.patch_embed(pixel_values.to(self.device, v.dtype))
        x = x + pos_emb.repeat(n_img, 1).to(x.dtype)
        per = pos_emb.shape[0]
        deepstack = []
        for i, blk in enumerate(v.blocks):
            if grad_ckpt and torch.is_grad_enabled():
                x = checkpoint(_vision_block, blk, x, cos, sin, n_img, per, use_reentrant=False)
            else:
                x = _vision_block(blk, x, cos, sin, n_img, per)
            if i in v.deepstack_visual_indexes:
                deepstack.append(v.deepstack_merger_list[v.deepstack_visual_indexes.index(i)](x))
        return v.merger(x), deepstack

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
            mask = ids == self.config.image_token_id
            x = x.masked_scatter(mask[:, None], image_embeds.to(x.dtype))
        return x

    @staticmethod
    def deepstack_add(x, layer_index, img_idx, deepstack):
        """After decoder layer `layer_index` (< 3), add that layer's DeepStack features to the image tokens' rows."""
        if deepstack is None or layer_index >= len(deepstack) or img_idx is None or not len(img_idx):
            return x
        return x.index_put((img_idx,), x[img_idx] + deepstack[layer_index].to(x.dtype))

    def logits(self, h):
        return self.lm_head(h)

    @classmethod
    def load(cls, model_dir, device="cuda", dtype=torch.bfloat16, num_layers=None):
        """`num_layers` keeps only the first decoder layers (small float32 models for exact gradient checks)."""
        model_dir = Path(model_dir)
        config = AutoConfig.from_pretrained(model_dir)
        if num_layers is not None:
            config.text_config.num_hidden_layers = num_layers
        with torch.device("meta"):
            model = cls(config)
        # Cast before allocating: float32 parameters of 8.8B would not fit on a 32 GB GPU. Buffers keep their dtype.
        for p in model.parameters():
            p.data = p.data.to(dtype)
        model = model.to_empty(device=device)
        # to_empty leaves buffers uninitialised; rebuild the rotary frequency tables.
        tc = config.text_config
        model.inv_freq.copy_(_inv_freq(tc.rope_parameters["rope_theta"], tc.head_dim))
        model.visual.rotary_pos_emb.__init__(config.vision_config)
        model.visual.rotary_pos_emb.to(device)
        index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
        params = dict(model.named_parameters())
        loaded = set()
        # One tensor at a time: a second full copy of the weights would not fit next to the model.
        with torch.no_grad():
            for file in sorted(set(index.values())):
                with safe_open(model_dir / file, framework="pt", device=str(device)) as f:
                    for key in f.keys():
                        name = checkpoint_name(key)
                        if name not in params:
                            if num_layers is not None and name.startswith("layers."):
                                continue
                            raise RuntimeError(f"checkpoint mismatch: unexpected {key}")
                        params[name].copy_(f.get_tensor(key))
                        loaded.add(name)
        missing = sorted(set(params) - loaded)
        if missing:
            raise RuntimeError(f"checkpoint mismatch: missing {missing[:5]}")
        return model


def _inv_freq(theta, head_dim):
    return (1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))).double()


def checkpoint_name(key):
    if key.startswith("model.language_model."):
        return key[len("model.language_model."):]
    if key.startswith("model.visual."):
        return "visual." + key[len("model.visual."):]
    if key == "lm_head.weight":
        return key
    raise KeyError(key)


def dense_forward(model, ids, pos, pixel_values=None, grid_thw=None):
    """Slow reference: hidden states (after the final norm) of a whole token stream with plain causal attention.

    ids [N], pos [3, N] on the model's device. Used to check the engine and the trainer, which see only a window.
    """
    img_idx = torch.nonzero(ids == model.config.image_token_id).squeeze(1)
    emb, deepstack = (model.image_embeds(pixel_values, grid_thw) if pixel_values is not None else (None, None))
    x = model.embed(ids, emb)
    cos, sin = model.rope(pos)
    for i, layer in enumerate(model.layers):
        attn = layer.self_attn
        q, k, v, _, _ = attn.project(layer.input_layernorm(x), cos, sin)
        o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                                           is_causal=True, enable_gqa=True)[0].transpose(0, 1)
        x = layer.finish(x, attn.output(o))
        x = model.deepstack_add(x, i, img_idx, deepstack)
    return model.norm(x)
