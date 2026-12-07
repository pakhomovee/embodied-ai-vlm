"""Where does the fast decode step spend time? Replay alone, eager static step, and cache-length effect."""
import sys
import time
from types import SimpleNamespace

import torch

sys.path.insert(0, "/data/craftax-rl")
from craftax_rl.flamingo_server import FlamingoEngine, Session  # noqa: E402

length = int(sys.argv[1]) if len(sys.argv) > 1 else 40960
engine = FlamingoEngine(SimpleNamespace(flamingo_root="/data/flamingo", max_model_len=length,
                                        checkpoint="/data/flamingo/checkpoints/vision-epoch-2-step14063-delta.pt"))
s = Session(engine)
s.current = torch.randn(81, 384, device="cuda", dtype=torch.bfloat16)
engine.refresh_stream(s)
engine.prefill(s, list(range(1000, 1500)))
for _ in range(4):
    engine.decode(s, 42)  # two warm-up steps, capture, replay


def timed(label, fn, n=100):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    print(f"[cache {length}] {label:40s} {(time.perf_counter() - t) / n * 1000:7.2f} ms")


timed("graph.replay() only", s.graph.replay)
timed("decode() incl. buffer updates + sync", lambda: int(engine.decode(s, 42).argmax()))
engine.use_graphs, graph = False, s.graph
s.graph = None
s.warm = 0
timed("eager static-cache step", lambda: int(engine.decode(s, 42).argmax()), n=20)
