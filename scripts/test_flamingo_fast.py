"""Check the static-cache + CUDA-graph decode path against the original DinoQwenPair forward, then time it."""
import sys
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, "/data/craftax-rl")
from craftax_rl.flamingo_server import FlamingoEngine, Session  # noqa: E402

engine = FlamingoEngine(SimpleNamespace(flamingo_root="/data/flamingo", max_model_len=40960,
                                        checkpoint="/data/flamingo/checkpoints/vision-epoch-2-step14063-delta.pt"))
model = engine.model
torch.manual_seed(0)
frame_a = torch.randn(81, 384, device="cuda", dtype=torch.bfloat16)
frame_b = torch.randn(81, 384, device="cuda", dtype=torch.bfloat16)


@torch.no_grad()
def reference(ids, past, previous, current):
    """The original server's per-call path: full pair forward with a dynamic cache."""
    valid = previous is not None
    frames = torch.stack([previous if valid else current, current]).unsqueeze(0)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model(torch.tensor([ids], device="cuda"), vision_features=frames,
                    previous_valid=torch.tensor([valid], device="cuda"),
                    delta_steps=torch.tensor([1 if valid else 0], device="cuda"),
                    past_key_values=past, use_cache=True, logits_to_keep=1)
    return out.logits[0, -1].float(), out.past_key_values


fast = Session(engine)
worst, mismatches, checked = 0.0, 0, 0
past = None
for turn, (previous, current) in enumerate([(None, frame_a), (frame_a, frame_b)]):
    prompt = list(range(3000 + 100 * turn, 3000 + 100 * turn + 60))
    fast.previous, fast.current = previous, current
    engine.refresh_stream(fast)
    ref_logits, past = reference(prompt, past, previous, current)
    fast_logits = engine.prefill(fast, prompt)
    for i in range(40):
        diff = (ref_logits - fast_logits).abs().max().item()
        worst = max(worst, diff)
        mismatches += int(ref_logits.argmax() != fast_logits.argmax())
        checked += 1
        token = int(ref_logits.argmax())
        ref_logits, past = reference([token], past, previous, current)
        fast_logits = engine.decode(fast, token)
print(f"checked {checked} positions over 2 turns: max |logit diff| {worst:.4f}, argmax mismatches {mismatches}, "
      f"graphs captured for buckets: {sorted(fast.graphs)}")


def time_decode(n=300):
    for _ in range(3):
        engine.decode(fast, 42)  # make sure this bucket's graph exists
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(n):
        int(engine.decode(fast, 42).argmax())  # the server needs each token on the CPU
    torch.cuda.synchronize()
    dt = (time.perf_counter() - start) / n
    print(f"fast decode: {dt * 1000:.2f} ms/token = {1 / dt:.0f} tok/s at cache length {fast.length}")


time_decode()
for chunk in range(10):
    engine.prefill(fast, list(range(5000, 6000)))
time_decode()
print(f"GPU memory allocated: {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
