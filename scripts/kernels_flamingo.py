"""Top GPU kernels of one eager static-cache decode step."""
import sys
from types import SimpleNamespace

import torch
from torch.profiler import ProfilerActivity, profile

sys.path.insert(0, "/data/craftax-rl")
from craftax_rl.flamingo_server import FlamingoEngine, Session  # noqa: E402

engine = FlamingoEngine(SimpleNamespace(flamingo_root="/data/flamingo", max_model_len=4096, no_cuda_graphs=True,
                                        checkpoint="/data/flamingo/checkpoints/vision-epoch-2-step14063-delta.pt"))
s = Session(engine)
s.current = torch.randn(81, 384, device="cuda", dtype=torch.bfloat16)
engine.refresh_stream(s)
engine.prefill(s, list(range(1000, 1500)))
for _ in range(3):
    engine.decode(s, 42)
torch.cuda.synchronize()
with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
    for _ in range(5):
        engine.decode(s, 42)
    torch.cuda.synchronize()
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=14, max_name_column_width=60))
print("attention implementation:", engine.model.language_model.config._attn_implementation)
