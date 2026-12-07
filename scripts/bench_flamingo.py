"""Time Flamingo decode steps: full path vs plain Qwen vs adapters with per-turn visual context precomputed."""
import sys
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, "/data/craftax-rl")
from craftax_rl.flamingo_server import FlamingoEngine, Session  # noqa: E402

engine = FlamingoEngine(SimpleNamespace(flamingo_root="/data/flamingo", max_model_len=40960,
                                        checkpoint="/data/flamingo/checkpoints/vision-epoch-2-step14063-delta.pt"))
model, lm = engine.model, engine.model.language_model
s = Session()
s.current = torch.randn(81, 384, device="cuda", dtype=torch.bfloat16)
prompt = list(range(1000, 2000))
engine.forward(s, prompt)
cache_len = s.length


def timed(label, fn, n=200):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    dt = (time.perf_counter() - start) / n
    print(f"{label:58s} {dt * 1000:6.2f} ms/token  {1 / dt:6.1f} tok/s")


timed("full path (engine.forward: pair forward + adapters)", lambda: engine.forward(s, [42]))

past = s.cache
def plain():
    global past
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        out = lm(input_ids=torch.tensor([[42]], device="cuda"), past_key_values=past, use_cache=True, logits_to_keep=1)
    past = out.past_key_values
timed("plain Qwen3-0.6B, adapters off (HF eager)", plain)

# Adapters on, but the per-turn visual context (projection, offsets, mask) computed once.
from craftax_flamingo.adapter import VisualContext  # noqa: E402
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    frames = torch.stack([s.current, s.current]).unsqueeze(0) + model.spatial_positions.to(torch.bfloat16)
    offsets, valid = model.temporal_inputs(torch.tensor([False], device="cuda"), torch.tensor([0], device="cuda"), 1, "cuda")
    media = model.adapter.vision_projection(frames.to(model.adapter.vision_projection[0].weight.dtype)) + offsets
    mask = valid[:, None, None, :].repeat_interleave(81, dim=-1)
ids = torch.tensor([[0, 1]], device="cuda")
def adapters_cached():
    global past
    model.adapter._context = VisualContext(media, ids, torch.ones(1, 1, dtype=torch.long, device="cuda"), mask)
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = lm(input_ids=torch.tensor([[42]], device="cuda"), past_key_values=past, use_cache=True, logits_to_keep=1)
    finally:
        model.adapter._context = None
    past = out.past_key_values
timed("adapters on, per-turn visual context precomputed", adapters_cached)
print("cache length at start:", cache_len)
