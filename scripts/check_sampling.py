"""Is the engine's sampling right? First-turn thinking length: Hugging Face generate vs the engine, same prompt,
temperature 1.0 over the full distribution, 16 samples each."""
import base64
import glob
import statistics
import sys
from pathlib import Path

import torch
from transformers import Qwen3_5ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax_rl.engine import Engine  # noqa: E402
from craftax_rl.prompts import RULES, first_turn  # noqa: E402

M = "/data/models/Qwen3.5-0.8B"
N = 16
png = Path(sorted(glob.glob("/data/craftax-rl/runs/engine-smoke/s0-r0/frames/*.png"))[0]).read_bytes()
engine = Engine(M, "cuda", max_games=N, kv_reserve_gb=14)
chat = engine.chat
ids = chat.system(RULES)
u, px, grid = chat.user(first_turn(), png)
ids += u

hf = Qwen3_5ForConditionalGeneration.from_pretrained(M, dtype=torch.bfloat16).cuda().eval()
inp = torch.tensor([ids], device="cuda")
kw = dict(pixel_values=px.cuda(), image_grid_thw=grid.cuda(), mm_token_type_ids=(inp == chat.image_pad).int())
hf_len = []
with torch.no_grad():
    for i in range(N):
        torch.manual_seed(i)
        out = hf.generate(inp, **kw, do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=1100)
        gen = out[0, len(ids):].tolist()
        hf_len.append(gen.index(chat.think_end) if chat.think_end in gen else len(gen))
del hf
torch.cuda.empty_cache()

engine.start()
url = "data:image/png;base64," + base64.b64encode(png).decode()
msgs = [{"role": "system", "content": RULES},
        {"role": "user", "content": [{"type": "text", "text": first_turn()}, {"type": "image_url", "image_url": {"url": url}}]}]
queues = [engine.submit(f"s{i}", msgs, dict(max_think=1100, max_reply=20, temperature=1.0)) for i in range(N)]
eng_len = []
for q in queues:
    while True:
        kind, value = q.get()
        if kind == "done":
            eng_len.append(value["usage"]["think_tokens"])
            break
for name, xs in (("HF generate", hf_len), ("engine", eng_len)):
    print(f"{name:12s} thinking tokens: median {statistics.median(xs):6.0f}  mean {statistics.mean(xs):6.0f}  "
          f"sorted {sorted(xs)}")
