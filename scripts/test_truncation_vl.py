"""Check round-level gradient truncation in qwen35.chunked.forward_chunk on a Qwen3-VL engine record.

With the loss on the last round only, truncation must give the gradient of "earlier rounds as constants":
  A: rounds [0, R-1) without gradients (carried), then round R-1 alone with gradients   (the definition)
  B: rounds [0, R) in one chunk with truncate_rounds=True                               (must equal A)
  C: rounds [0, R) in one chunk without truncation                                      (control: differs from A)
Gradients are compared on a few weight matrices. In bf16 the comparison is blurred by rounding noise (a round computed
inside a longer chunk rounds differently); --fp32-layers N runs the exact check on the first N decoder layers in float32.

    python scripts/test_truncation_vl.py [--fp32-layers 4]
    (after scripts/test_engine_vl.py wrote /data/cache/engine_vl_records.pt)
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.qwen35.chunked import Carry, forward_chunk, stream_from_record  # noqa: E402
from craftax_rl.qwen35.tokens import Chat  # noqa: E402
from craftax_rl.qwen3vl.model import Qwen3VL  # noqa: E402

MODEL = "/data/models/Qwen3-VL-8B-Thinking"
ap = argparse.ArgumentParser()
ap.add_argument("--fp32-layers", type=int, help="exact check: only the first N decoder layers, in float32")
args = ap.parse_args()
dev = "cuda"
if args.fp32_layers:
    model = Qwen3VL.load(MODEL, dev, dtype=torch.float32, num_layers=args.fp32_layers)
else:
    model = Qwen3VL.load(MODEL, dev)
chat = Chat(MODEL)
model.requires_grad_(False)
n = len(model.layers)
watched = {"layer 0 q_proj": model.layers[0].self_attn.q_proj.weight,
           f"layer {n // 2} down_proj": model.layers[n // 2].mlp.down_proj.weight,
           "lm_head": model.lm_head.weight}
for p in watched.values():
    p.requires_grad_(True)

rec = torch.load("/data/cache/engine_vl_records.pt", weights_only=False)["B"]
stream = stream_from_record(rec, chat, dev)
R = len(rec["forced"])
sampled = torch.nonzero(rec["sampled"]).squeeze(1).to(dev)
last = sampled[sampled >= int(stream.round_start[R - 1])]
targets = stream.ids[last]


def embeds(ra, rb):
    pix = torch.cat([stream.pixels[r] for r in range(ra, rb)]).to(dev)
    grid = torch.cat([stream.grids[r] for r in range(ra, rb)]).to(dev)
    return model.image_embeds(pix, grid)


def loss_of(hidden, a):
    logits = model.logits(hidden[last - 1 - a]).float()
    return torch.log_softmax(logits, -1).gather(1, targets[:, None]).sum()


def grads(method):
    for p in watched.values():
        p.grad = None
    carry = Carry()
    if method in ("A", "A2"):
        # A2: the same math with the earlier rounds in two chunks, so its distance to A is the bf16 noise floor.
        splits = [(0, R - 1)] if method == "A" else [(0, R // 2), (R // 2, R - 1)]
        with torch.no_grad():
            for ra, rb in splits:
                forward_chunk(model, stream, carry, ra, rb, embeds(ra, rb), grad_ckpt=False)
        h, a = forward_chunk(model, stream, carry, R - 1, R, embeds(R - 1, R), grad_ckpt=True)
    else:
        h, a = forward_chunk(model, stream, carry, 0, R, embeds(0, R), grad_ckpt=True, truncate_rounds=method == "B")
    loss = loss_of(h, a)
    loss.backward()
    return float(loss.detach()), {k: p.grad.float().cpu() for k, p in watched.items()}


methods = ("A", "A2", "B", "C")
results = {m: grads(m) for m in methods}
print(f"{len(last)} sampled tokens in the last round; losses: " +
      ", ".join(f"{m} {results[m][0]:.3f}" for m in methods), flush=True)
ok = True
for name in watched:
    ga = results["A"][1][name]
    rel = lambda m: float((results[m][1][name] - ga).norm() / ga.norm())
    print(f"{name:20s} distance to A, relative: noise floor A2 {rel('A2'):.4f}   truncated B {rel('B'):.4f}   "
          f"untruncated C {rel('C'):.4f}", flush=True)
    if args.fp32_layers:
        # The output layer sees only the final hidden states, which are the same in A, B and C.
        ok &= rel("B") < 1e-3 and (name == "lm_head" or rel("C") > 10 * rel("B"))
    else:
        ok &= rel("B") < rel("C")
print("PASS" if ok else "FAIL", flush=True)
