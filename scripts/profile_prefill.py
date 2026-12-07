"""Where does a batched prefill spend its time? Times each stage of Engine._start_turns for 16 fresh sessions."""
import glob
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.engine import Engine  # noqa: E402
from craftax_rl.prompts import RULES, first_turn  # noqa: E402
from craftax_rl.qwen35.tokens import positions  # noqa: E402

dev = "cuda"
engine = Engine("/data/models/Qwen3.5-0.8B", dev, max_games=64, use_graphs=False)
png = Path(sorted(glob.glob("/data/craftax-rl/runs/qwen3.5-0.8b-demo/s0-r0/frames/*.png"))[0]).read_bytes()
timer = {}


def tick(name, t0):
    torch.cuda.synchronize()
    timer[name] = timer.get(name, 0) + time.perf_counter() - t0
    return time.perf_counter()


with torch.inference_mode():
    for trial in range(3):
        timer.clear()
        sess = [engine._open(f"p{trial}-{i}", RULES) for i in range(16)]
        t = time.perf_counter()
        prepared = [engine.chat.user(first_turn(), png) for _ in sess]
        t = tick("tokenize + image processor", t)
        toks, poss = [], []
        for s, (ids, px, g) in zip(sess, prepared):
            s.grid_hw = (18, 18)
            s.rounds.append(s.length)
            s.round_pos.append(s.next_pos)
            pos, s.next_pos = positions(ids, engine.chat.image_pad, s.grid_hw, start=s.next_pos)
            toks.append(ids)
            poss.append(pos)
        t = tick("positions", t)
        emb = engine.model.image_embeds(torch.cat([p for _, p, _ in prepared]).to(dev),
                                        torch.cat([g for _, _, g in prepared]).to(dev))
        t = tick("vision encoder", t)
        h, _, _ = engine._forward(sess, toks, poss, emb)
        t = tick("language model prefill", t)
        engine._sample(h, torch.ones(len(sess), device=dev))
        t = tick("sample", t)
        for s in sess:
            engine._close(s.sid, write=False)
        print(f"trial {trial}: " + ", ".join(f"{k} {v * 1000:.0f} ms" for k, v in timer.items()), flush=True)

    # Inside the language-model prefill.
    import cProfile
    import pstats
    sess = [engine._open(f"q-{i}", RULES) for i in range(16)]
    prepared = [engine.chat.user(first_turn(), png) for _ in sess]
    toks, poss = [], []
    for s, (ids, px, g) in zip(sess, prepared):
        s.grid_hw = (18, 18)
        s.rounds.append(s.length)
        s.round_pos.append(s.next_pos)
        pos, s.next_pos = positions(ids, engine.chat.image_pad, s.grid_hw, start=s.next_pos)
        toks.append(ids)
        poss.append(pos)
    emb = engine.model.image_embeds(torch.cat([p for _, p, _ in prepared]).to(dev),
                                    torch.cat([g for _, _, g in prepared]).to(dev))
    pr = cProfile.Profile()
    pr.enable()
    engine._forward(sess, toks, poss, emb)
    torch.cuda.synchronize()
    pr.disable()
    pstats.Stats(pr).sort_stats("cumulative").print_stats(18)
