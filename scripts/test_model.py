"""Milestone 1: our Qwen3.5 code matches Hugging Face, and chunking with carried state changes nothing.

Usage: python scripts/test_model.py [--model /data/models/Qwen3.5-0.8B]
"""
import argparse
import glob
import sys
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.prompts import RULES, feedback, first_turn  # noqa: E402
from craftax_rl.qwen35.chunked import Carry, Stream, forward_chunk  # noqa: E402
from craftax_rl.qwen35.model import Qwen35  # noqa: E402
from craftax_rl.qwen35.tokens import Chat, positions  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="/data/models/Qwen3.5-0.8B")
p.add_argument("--frames", default="/data/craftax-rl/runs/qwen3.5-0.8b-demo/s0-r0/frames")
args = p.parse_args()
dev = "cuda"
torch.manual_seed(0)

frames = [Path(f).read_bytes() for f in sorted(glob.glob(args.frames + "/*.png"))[:3]]
chat = Chat(args.model)
reply1 = "Trees are to my left. I should collect wood first.\n</think>\n\n{\"action\": \"LEFT\"}"
reply2 = "I moved left. Facing the tree now.\n</think>\n\n{\"action\": \"DO\"}"
text1 = first_turn()
text2 = feedback(1, "LEFT", True, "moved left", 0.0, [], 0)
text3 = feedback(2, "DO", True, "used DO on tree, wood +1", 1.0, ["COLLECT_WOOD"], 1)

# Our stream: system, then rounds (user + generation prompt + reply tokens + round end).
ids = chat.system(RULES)
round_start, pixels, grids = [len(ids)], [], []
for text, png, reply in ((text1, frames[0], reply1), (text2, frames[1], reply2), (text3, frames[2], None)):
    u, px, g = chat.user(text, png)
    ids += u
    pixels.append(px)
    grids.append(g)
    if reply is not None:
        r = chat.encode(reply) + [chat.im_end]
        ids += r + chat.round_end(r[-1])
        round_start.append(len(ids))
round_start.append(len(ids))

# Hugging Face reference built from the chat template with the same conversation.
template = (Path(__file__).resolve().parents[1] / "templates/qwen3_5_keep_thinking.jinja").read_text()
proc = AutoProcessor.from_pretrained(args.model)
img = lambda: {"type": "image"}
msgs = [{"role": "system", "content": RULES},
        {"role": "user", "content": [{"type": "text", "text": text1}, img()]},
        {"role": "assistant", "content": "<think>\n" + reply1},
        {"role": "user", "content": [{"type": "text", "text": text2}, img()]},
        {"role": "assistant", "content": "<think>\n" + reply2},
        {"role": "user", "content": [{"type": "text", "text": text3}, img()]}]
prompt = proc.apply_chat_template(msgs, chat_template=template, add_generation_prompt=True, enable_thinking=True,
                                  tokenize=False)
from PIL import Image  # noqa: E402
import io  # noqa: E402
enc = proc(text=[prompt], images=[Image.open(io.BytesIO(f)).convert("RGB") for f in frames], return_tensors="pt")
hf_ids = enc["input_ids"][0].tolist()
if hf_ids != ids:
    n = next((i for i, (x, y) in enumerate(zip(hf_ids, ids)) if x != y), min(len(hf_ids), len(ids)))
    print("TOKEN MISMATCH at", n, "len", len(hf_ids), len(ids))
    print(" hf :", repr(chat.tok.decode(hf_ids[max(0, n - 10):n + 10])))
    print(" our:", repr(chat.tok.decode(ids[max(0, n - 10):n + 10])))
else:
    print(f"tokens match the chat template ({len(ids)} tokens)")

hf_logits = {}
for dtype in (torch.float32, torch.bfloat16):
    hf = Qwen3_5ForConditionalGeneration.from_pretrained(args.model, dtype=dtype, attn_implementation="sdpa").to(dev).eval()
    with torch.no_grad():
        hf_logits[dtype] = hf(**{k: v.to(dev) for k, v in enc.items()}).logits[0].float()
    if dtype == torch.float32:
        del hf
grid_hw = (int(grids[0][0, 1]) // 2, int(grids[0][0, 2]) // 2)
pos, _ = positions(ids, chat.image_pad, grid_hw)
hf_pos, _ = hf.model.get_rope_index(enc["input_ids"].to(dev), enc["mm_token_type_ids"].to(dev),
                                    image_grid_thw=enc["image_grid_thw"].to(dev))
print("positions match HF:", torch.equal(pos.to(dev), hf_pos[:, 0]))
del hf
torch.cuda.empty_cache()

model = Qwen35.load(args.model, dev).eval()
n_rounds = len(round_start) - 1
stream = Stream(ids=torch.tensor(ids, device=dev), pos=pos.to(dev), round_start=torch.tensor(round_start, device=dev),
                window=torch.zeros(n_rounds, dtype=torch.long, device=dev), pixels=pixels, grids=grids)


def run(chunks):
    carry, outs = Carry(), []
    with torch.no_grad():
        for ra, rb in chunks:
            emb = torch.cat([model.image_embeds(stream.pixels[r].to(dev), stream.grids[r].to(dev)) for r in range(ra, rb)])
            h, a = forward_chunk(model, stream, carry, ra, rb, emb, grad_ckpt=False)
            outs.append(model.logits(h).float())
    return torch.cat(outs)


def compare(name, x, ref):
    """Next-token log-prob error on the text tokens the model would be scored on (not image placeholders)."""
    lx, lr = torch.log_softmax(x, -1), torch.log_softmax(ref, -1)
    tgt = torch.tensor(ids[1:], device=dev)
    text = tgt != chat.image_pad
    dl = (lx[:-1].gather(1, tgt[:, None]) - lr[:-1].gather(1, tgt[:, None])).abs()[text]
    kl = (lr.exp() * (lr - lx)).sum(-1)[:-1][text]
    agree = (x.argmax(-1) == ref.argmax(-1))[:-1][text].float().mean().item()
    print(f"{name:34s} logprob |diff| mean {dl.mean():.4f} max {dl.max():.4f}; KL mean {kl.mean():.5f}; "
          f"argmax agree {agree:.4f}")


truth = hf_logits[torch.float32]
compare("HF bf16 vs HF fp32", hf_logits[torch.bfloat16], truth)
one = run([(0, n_rounds)])
compare("ours bf16 (1 chunk) vs HF fp32", one, truth)
three = run([(0, 1), (1, 2), (2, 3)])
compare("ours bf16 (3 chunks) vs HF fp32", three, truth)
