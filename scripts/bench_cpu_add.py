"""How fast can the CPU add a bf16 gradient into a float32 sum? (GradOffload's worker does this for every block.)

    python scripts/bench_cpu_add.py
"""
import time
from concurrent.futures import ThreadPoolExecutor

import torch

N = 218_000_000  # about one decoder layer of Qwen3-VL-8B
src = torch.randn(N).to(torch.bfloat16)
dst = torch.zeros(N)
gib = N * 2 / 2 ** 30
print(f"torch threads {torch.get_num_threads()}, interop {torch.get_num_interop_threads()}; one tensor {gib:.2f} GiB bf16")


def timed(name, fn, reps=3):
    fn()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    dt = (time.perf_counter() - t0) / reps
    print(f"{name:55s} {dt * 1000:7.1f} ms = {gib / dt:6.1f} GiB/s of bf16 gradient", flush=True)


timed("dst.add_(src)  (fp32 += bf16, type promotion)", lambda: dst.add_(src))
timed("dst.add_(src.float())", lambda: dst.add_(src.float()))
tmp = torch.empty(N)
timed("tmp.copy_(src); dst.add_(tmp)", lambda: (tmp.copy_(src), dst.add_(tmp)))
timed("bit shift: (int16 -> int32) << 16 viewed as fp32, add", lambda: dst.add_(
    (src.view(torch.int16).to(torch.int32) << 16).view(torch.float32)))
fused = torch.compile(lambda d, s: d.add_(s.float()))
timed("torch.compile fused d.add_(s.float())", lambda: fused(dst, src))
for workers in (8, 16, 28):
    pool = ThreadPoolExecutor(workers)
    parts = workers * 4
    step = (N + parts - 1) // parts
    def chunked(pool=pool, step=step, parts=parts):
        list(pool.map(lambda k: dst[k * step:(k + 1) * step].add_(src[k * step:(k + 1) * step]), range(parts)))
    timed(f"{workers} threads, {parts} pieces, fp32 += bf16", chunked)
    def chunked_copy(pool=pool, step=step, parts=parts):
        def one(k):
            sl = slice(k * step, (k + 1) * step)
            t = tmp[sl]
            t.copy_(src[sl])
            dst[sl].add_(t)
        list(pool.map(one, range(parts)))
    timed(f"{workers} threads, {parts} pieces, copy to fp32 then add", chunked_copy)
