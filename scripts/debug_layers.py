"""Compare our model with Hugging Face layer by layer on a short text + image prompt."""
import glob
import sys
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.qwen35.chunked import Carry, Stream, forward_chunk  # noqa: E402
from craftax_rl.qwen35.model import Qwen35  # noqa: E402
from craftax_rl.qwen35.tokens import Chat, positions  # noqa: E402
import craftax_rl.qwen35.chunked as ch  # noqa: E402

M = "/data/models/Qwen3.5-0.8B"
dev = "cuda"
png = Path(sorted(glob.glob("/data/craftax-rl/runs/qwen3.5-0.8b-demo/s0-r0/frames/*.png"))[0]).read_bytes()
chat = Chat(M)
use_image = "--image" in sys.argv
sys_ids = chat.system("You are a helpful assistant that plays games.")
if use_image:
    u, px, g = chat.user("Describe the picture.", png)
else:
    u = chat.encode("<|im_start|>user\nCount from one to twenty in words, then explain why.<|im_end|>\n<|im_start|>assistant\n<think>\n")
    px = g = None
ids = sys_ids + u
grid_hw = (18, 18)
pos, _ = positions(ids, chat.image_pad, grid_hw)

hf = Qwen3_5ForConditionalGeneration.from_pretrained(M, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
hf_h = {}
for i, layer in enumerate(hf.model.language_model.layers):
    layer.register_forward_hook(lambda m, inp, out, i=i: hf_h.__setitem__(i, (out[0] if isinstance(out, tuple) else out).detach()))
hf.model.language_model.embed_tokens.register_forward_hook(lambda m, i, o: hf_h.__setitem__("emb", o.detach()))
kw = dict(input_ids=torch.tensor([ids], device=dev))
if use_image:
    kw.update(pixel_values=px.to(dev), image_grid_thw=g.to(dev),
              mm_token_type_ids=(torch.tensor([ids], device=dev) == chat.image_pad).int())
with torch.no_grad():
    hf_logits = hf(**kw).logits[0].float()
    if use_image:
        hf_img = hf.model.get_image_features(px.to(dev), g.to(dev)).pooler_output[0]
del hf
model = Qwen35.load(M, dev).eval()
ours = {}
for i, layer in enumerate(model.layers):
    layer.register_forward_hook(lambda m, inp, out, i=i: None)
orig_full, orig_lin = ch._layer_full, ch._layer_linear
idx = {"n": 0}


def wrap(fn):
    def inner(*a, **k):
        out = fn(*a, **k)
        ours[idx["n"]] = out[0].detach()
        idx["n"] += 1
        return out
    return inner


ch._layer_full, ch._layer_linear = wrap(orig_full), wrap(orig_lin)
stream = Stream(ids=torch.tensor(ids, device=dev), pos=pos.to(dev),
                round_start=torch.tensor([len(sys_ids), len(ids)], device=dev),
                window=torch.zeros(1, dtype=torch.long, device=dev))
with torch.no_grad():
    emb = model.image_embeds(px.to(dev), g.to(dev)) if use_image else None
    if use_image:
        print("image embeds max|diff|", (emb.float() - hf_img.float()).abs().max().item(),
              "scale", hf_img.float().abs().max().item())
    h, _ = forward_chunk(model, stream, Carry(), 0, 1, emb, grad_ckpt=False)
    logits = model.logits(h).float()
for i in range(len(model.layers)):
    d = (ours[i].float() - hf_h[i][0].float()).abs()
    print(f"layer {i:2d} {model.layers[i].kind:16s} max|diff| {d.max():.4f} mean {d.mean():.5f}  scale {hf_h[i].float().abs().mean():.3f}")
print("logits argmax agreement", (logits.argmax(-1) == hf_logits.argmax(-1)).float().mean().item())
