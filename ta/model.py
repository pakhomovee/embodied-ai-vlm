"""Joint TA reference. Rebuild bounded context for both decoder passes."""

import hashlib
from collections import OrderedDict
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image
from torch import nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoTokenizer,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from .core import ACTIONS, GOALS, MODEL, PLANS, REV
from .memory import FrameMemory


def preprocess(frame, size=448):
    img = (
        Image.fromarray(frame)
        .convert("RGB")
        .resize((size, size), Image.Resampling.BICUBIC)
    )
    pixels = torch.from_numpy(np.array(img)).permute(2, 0, 1).float().div_(255)
    for channel, mean, std in zip(pixels, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]):
        channel.sub_(mean).div_(std)
    return pixels


def pretrained(source, dtype):
    # InternViT builds drop-path rates with linspace().item(). Keep ordinary
    # construction tensors on CPU and place only parameters on meta.
    from accelerate import init_empty_weights
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    cfg = AutoConfig.from_pretrained(source, revision=REV, trust_remote_code=True)
    with init_empty_weights():
        base = AutoModel.from_config(
            cfg, trust_remote_code=True, use_flash_attn=False, torch_dtype=dtype
        )
    path = (
        Path(source) / "model.safetensors"
        if Path(source).is_dir()
        else hf_hub_download(source, "model.safetensors", revision=REV)
    )
    base.load_state_dict(load_file(str(path)), strict=True, assign=True)
    return base.to(dtype=dtype)


class Adapter(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, rank, bias=False)
        self.up = nn.Linear(rank, base.out_features, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x.float())).to(x.dtype)


class Block(nn.Module):
    def __init__(self, language):
        super().__init__()
        self.vision = nn.MultiheadAttention(128, 4, batch_first=True)
        self.vnorm = nn.LayerNorm(128)
        if language:
            self.language = nn.MultiheadAttention(128, 4, batch_first=True)
            self.lnorm = nn.LayerNorm(128)
        self.ff = nn.Sequential(nn.Linear(128, 512), nn.GELU(), nn.Linear(512, 128))
        self.norm = nn.LayerNorm(128)

    def forward(self, q, v, h):
        q = self.vnorm(q + self.vision(q, v, v, need_weights=False)[0])
        if h is not None:
            q = self.lnorm(q + self.language(q, h, h, need_weights=False)[0])
        return self.norm(q + self.ff(q))


class Expert(nn.Module):
    def __init__(self, width, language):
        super().__init__()
        self.visual = nn.Linear(width, 128)
        if language:
            self.text = nn.Linear(width, 128)
        self.frame = nn.Embedding(3, 128)
        self.goal = nn.Embedding(len(GOALS), 128)
        self.hist = nn.Embedding(17 * 8, 128)
        self.query = nn.Parameter(torch.zeros(128))
        self.blocks = nn.ModuleList([Block(language) for _ in range(2)])
        self.out = nn.Linear(128, 17)

    def forward(self, v, h, goal, history):
        q = self.query + self.goal.weight[goal]
        if history:
            idx = [17 * i + a for i, (_, a) in enumerate(reversed(history))]
            q = q + self.hist.weight[idx].mean(0)
        v = self.visual(v.float()) + self.frame.weight[-len(v) :, None, :]
        v = v.reshape(1, -1, 128)
        h = self.text(h.float()) if h is not None else None
        q = q.reshape(1, 1, 128)
        for b in self.blocks:
            q = b(q, v, h)
        return self.out(q[0])


class Policy(nn.Module):
    def __init__(self, arm, tiny=False, source=MODEL, base=None, memory=0):
        super().__init__()
        self.arm = arm
        self.tiny = tiny
        self.tok = AutoTokenizer.from_pretrained(source, revision=REV, use_fast=False)
        self.cache = OrderedDict()
        if tiny:
            width = 32
            self.lm = Qwen2ForCausalLM(
                Qwen2Config(
                    vocab_size=len(self.tok),
                    hidden_size=width,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    tie_word_embeddings=True,
                )
            )
            self.vision = nn.Sequential(nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(2))
            self.connector = nn.Linear(3, width)
        else:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            if base is None:
                base = pretrained(source, dtype)
            self.base = base
            self.lm = base.language_model
            width = self.lm.config.hidden_size
        self.requires_grad_(False)
        if arm != "A":
            for layer in self.lm.model.layers:
                for key in ("q_proj", "v_proj"):
                    setattr(
                        layer.self_attn, key, Adapter(getattr(layer.self_attn, key))
                    )
        self.memory = None
        if memory:
            assert arm == "C" and memory in (32, 64)
            self.memory = FrameMemory(width, memory, len(self.lm.model.layers))
            self.memory.attach(self.lm.model.layers)
        self.expert = Expert(width, arm != "A")

    def stamp(self):
        if self.expert.query.is_cuda:
            torch.cuda.synchronize()
        return perf_counter()

    @torch.no_grad()
    def see(self, frame, times):
        start = self.stamp()
        key = (frame.shape, hashlib.sha256(frame.tobytes()).digest())
        if key in self.cache:
            self.cache.move_to_end(key)
            times["lookup"] += self.stamp() - start
            return self.cache[key]
        size = 16 if self.tiny else 448
        pixels = preprocess(frame, size)
        x = pixels[None].to(self.expert.query.device, dtype=self.lm.dtype)
        end = self.stamp()
        times["preprocess"] += end - start
        v = (
            self.connector(self.vision(x).transpose(1, 2))
            if self.tiny
            else self.base.extract_feature(x)
        )
        times["encode"] += self.stamp() - end
        self.cache[key] = v[0]
        if len(self.cache) > 64:
            self.cache.popitem(last=False)
        return v[0]

    def embed(self, ids):
        return self.lm.get_input_embeddings()(
            torch.tensor(ids, device=self.expert.query.device, dtype=torch.long)
        )

    def encode(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def context(self, v, s, goal, plan):
        seq = [self.embed(self.encode("<|im_start|>user\n"))]
        for features in [] if self.memory else v:
            seq.extend(
                [
                    self.embed(self.encode("<img>")),
                    features,
                    self.embed(self.encode("</img>\n")),
                ]
            )
        prompt = f"Objective: {GOALS[goal]}\nPlan: {plan}\nExecuted: "
        prompt += " ".join(f"{t}:{ACTIONS[a]}" for t, a in s.actions)
        seq.append(self.embed(self.encode(prompt + "\nPrevious thoughts: ")))
        for ids in s.previous:
            seq.append(self.embed(ids))
        seq.append(
            self.embed(
                self.encode("\nNext thought:<|im_end|>\n<|im_start|>assistant\n")
            )
        )
        seq.append(self.embed(s.prefix))
        return torch.cat(seq)[None]

    def cycle(self, frames, s, goal, target=None, use_teacher=False, plan=None):
        tm = dict(lookup=0.0, preprocess=0.0, encode=0.0)
        start = self.stamp()
        v = torch.stack([self.see(f, tm) for f in frames])
        if self.memory:
            self.memory.set_frames(
                v, [(f.shape, hashlib.sha256(f.tobytes()).digest()) for f in frames]
            )
        vis = self.stamp()
        tm["memory"] = vis - start - sum(tm.values())
        pre = post = token = logits = None
        if self.arm != "A":
            ctx = self.context(v, s, goal, PLANS[goal] if plan is None else plan)
            prefill = self.lm.model(inputs_embeds=ctx, use_cache=bool(self.memory))
            before = prefill.last_hidden_state
            pre = before[:, -8:]
            tm["prefill"] = self.stamp() - vis
            if self.arm == "C":
                begin = self.stamp()
                logits = self.lm.lm_head(before[:, -1]).float()
                token = (
                    target
                    if use_teacher and target is not None
                    else int(logits.argmax(-1).item())
                )
                tm["predict"] = self.stamp() - begin
                begin = self.stamp()
                next_embed = self.embed([token])[None]
                if self.memory:
                    latest = self.lm.model(
                        inputs_embeds=next_embed,
                        past_key_values=prefill.past_key_values,
                        use_cache=True,
                    ).last_hidden_state
                    post = torch.cat([pre, latest], dim=1)[:, -8:]
                else:
                    ctx = torch.cat([ctx, next_embed], dim=1)
                    post = self.lm.model(
                        inputs_embeds=ctx, use_cache=False
                    ).last_hidden_state[:, -8:]
                tm["consume"] = self.stamp() - begin
        begin = self.stamp()
        a = self.expert(v, pre, goal, s.actions)
        b = self.expert(v, post, goal, s.actions) if post is not None else a
        tm["expert"] = self.stamp() - begin
        return a, b, token, logits, tm

    def trainables(self):
        return {k: v for k, v in self.named_parameters() if v.requires_grad}
