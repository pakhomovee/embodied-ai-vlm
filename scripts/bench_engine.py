"""Milestone 3: engine speed.

Part 1 times one batched decode step (CUDA graph) for B games whose windows hold L tokens each (synthetic KV contents;
the cost depends only on the lengths). Part 2 plays real turns (1,024-token thinking cap) with B concurrent games and
reports generated tokens/s, including prefills and Python overhead.
"""
import argparse
import base64
import glob
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.engine import BS, NSYSB, Engine  # noqa: E402
from craftax_rl.prompts import RULES, feedback, first_turn  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--model", default="/data/models/Qwen3.5-0.8B")
p.add_argument("--part", default="12")
p.add_argument("--games", default="1,8,16,32,64")
p.add_argument("--rounds", type=int, default=2)
args = p.parse_args()
dev = "cuda"
engine = Engine(args.model, dev, max_games=64)
print(f"KV pool: {engine.num_blocks} blocks = {engine.num_blocks * BS:,} tokens", flush=True)

if "1" in args.part:
    S = 700
    with torch.inference_mode():
        for L in (2_000, 20_000, 75_000, 145_000):
            for B in (1, 8, 16, 32, 64):
                blocks_per = (S + BS - 1) // BS + L // BS + 1
                if B * blocks_per > engine.num_blocks - 1:
                    continue
                nxt = 1
                for g in range(B):
                    row = torch.zeros(NSYSB + engine.ring, dtype=torch.int32)
                    for t in range((S + BS - 1) // BS):
                        row[t] = nxt
                        nxt += 1
                    for lb in range(L // BS + 1):
                        row[NSYSB + lb % engine.ring] = nxt
                        nxt += 1
                    engine.table[g] = row.to(dev)
                    engine.sys_len_t[g] = S
                    engine.win_lo_t[g] = S
                engine.d_slots[:B] = torch.arange(B, dtype=torch.int32, device=dev)
                engine.d_qidx[:B] = S + L - 1
                engine.d_wblk[:B] = 1
                engine.d_woff[:B] = 0
                engine.d_pos[:, :B] = S + L
                engine.d_temp[:B] = 1.0
                for _ in range(3):
                    engine._decode_run(B)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                n = 30
                for _ in range(n):
                    out = engine._decode_run(B)
                    out[0][:B].tolist()
                dt = (time.perf_counter() - t0) / n
                print(f"window {L:7,d} tokens  games {B:3d}: step {dt * 1000:6.2f} ms -> {B / dt:7.0f} tokens/s",
                      flush=True)
    engine.table.zero_()
    engine.sys_len_t.fill_(1)
    engine.win_lo_t.fill_(1)

if "2" in args.part:
    engine.start()
    frames = [Path(f).read_bytes() for f in sorted(glob.glob("/data/craftax-rl/runs/qwen3.5-0.8b-demo/s0-r0/frames/*.png"))]
    url = lambda png: "data:image/png;base64," + base64.b64encode(png).decode()
    params = dict(max_think=1024, max_reply=20, temperature=1.0)
    for B in [int(x) for x in args.games.split(",")]:
        counts = [0] * B
        forced = [0] * B

        def play(g, run):
            sid = f"bench-{run}-{g}"
            for t in range(args.rounds):
                text = first_turn() if t == 0 else feedback(t, "NOOP", True, "no visible effect", 0.0, [], 0)
                user = {"role": "user", "content": [{"type": "text", "text": text},
                                                    {"type": "image_url", "image_url": {"url": url(frames[t % len(frames)])}}]}
                msgs = [{"role": "system", "content": RULES}, user] if t == 0 else [{"role": "assistant", "content": ""}, user]
                q = engine.submit(sid, msgs, params)
                while True:
                    kind, value = q.get()
                    if kind == "done":
                        counts[g] += value["usage"]["completion_tokens"]
                        forced[g] += value["budget_forced"]
                        break
                    if kind == "error":
                        raise RuntimeError(value)
            engine.close_session(sid, write=False)

        for k in ("t_prefill", "t_decode", "t_gpu", "steps", "batch_sum", "prefills"):
            engine.stats[k] = 0
        t0 = time.perf_counter()
        threads = [threading.Thread(target=play, args=(g, B)) for g in range(B)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        dt = time.perf_counter() - t0
        print(f"real turns, {B:3d} games x {args.rounds} rounds: {sum(counts):7,d} tokens in {dt:6.1f} s -> "
              f"{sum(counts) / dt:7.0f} tokens/s  ({sum(forced)}/{B * args.rounds} turns budget-forced)", flush=True)
        st = engine.stats
        print(f"    prefill {st['t_prefill']:.1f} s ({st['prefills']} turns), decode {st['t_decode']:.1f} s "
              f"(GPU {st['t_gpu']:.1f} s), {st['steps']} steps, mean batch {st['batch_sum'] / max(1, st['steps']):.1f}",
              flush=True)
