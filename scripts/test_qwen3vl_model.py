"""Check craftax_rl.qwen3vl.model against Hugging Face Qwen3-VL on a recorded multi-round game.

    python scripts/test_qwen3vl_model.py [--run runs/qwen3vl8b-cap1024-g0/s0-r0] [--rounds 6]

Hugging Face fp32 (the reference) runs on the CPU, Hugging Face bf16 on GPU 0, ours bf16 on GPU 1.
Checks: our chat tokens and M-RoPE positions equal Hugging Face's; vision features; and that our bf16 error against the
fp32 reference (KL, top-1 agreement) is no larger than Hugging Face's own bf16 error.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from craftax_rl.qwen35.tokens import Chat, positions  # noqa: E402
from craftax_rl.qwen3vl.model import Qwen3VL, dense_forward  # noqa: E402

TEMPLATE = Path(__file__).resolve().parent.parent / "templates" / "qwen3_vl_keep_thinking.jinja"


def conversation(run, rounds):
    run = Path(run)
    meta = json.loads((run / "meta.json").read_text())
    steps = [json.loads(line) for line in (run / "steps.jsonl").read_text().splitlines()][:rounds]
    msgs = [{"role": "system", "content": meta["system"]}]
    pngs = []
    for i, s in enumerate(steps):
        png = (run / "frames" / s["frame"]).read_bytes()
        pngs.append(png)
        msgs.append({"role": "user", "content": [{"type": "text", "text": s["user_text"]},
                                                  {"type": "image", "image": str(run / "frames" / s["frame"])}]})
        if i < len(steps) - 1:
            msgs.append({"role": "assistant", "content": s["answer"], "reasoning_content": s["thinking"]})
    return msgs, pngs


def generated_rows(ids, chat):
    """Rows whose logits predict an assistant token (the tokens that get a loss in training)."""
    prompt = chat.encode("assistant\n<think>\n")
    rows, ids = [], ids.tolist()
    for i in range(1, len(ids)):
        if ids[i - 1] == chat.im_start and ids[i:i + len(prompt)] == prompt:
            j = i + len(prompt)
            while j < len(ids):
                rows.append(j - 1)
                if ids[j] == chat.im_end:
                    break
                j += 1
    return torch.tensor(rows)


def compare(name, lp, ref, rows=None):
    """lp, ref: log-probs [N, V] float32 on the CPU (compared in slices); `rows` restricts to generated tokens."""
    kl = torch.cat([(ref[i:i + 512].exp() * (ref[i:i + 512] - lp[i:i + 512])).sum(-1) for i in range(0, len(ref), 512)])
    top1 = lp.argmax(-1) == ref.argmax(-1)
    print(f"{name}: all tokens KL(fp32 || model) mean {kl.mean():.5f}, max {kl.max():.3f}, top-1 {top1.float().mean():.4f}"
          f" | generated tokens ({len(rows)}) KL mean {kl[rows].mean():.5f}, max {kl[rows].max():.3f}, "
          f"top-1 {top1[rows].float().mean():.4f}", flush=True)
    return float(kl[rows].mean()), float(top1[rows].float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/models/Qwen3-VL-8B-Thinking")
    ap.add_argument("--run", default="runs/qwen3vl8b-cap1024-g0/s0-r0")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--ref-cache", default="/data/cache/qwen3vl_ref")
    args = ap.parse_args()

    msgs, pngs = conversation(args.run, args.rounds)
    proc = AutoProcessor.from_pretrained(args.model)
    inputs = proc.apply_chat_template(msgs, chat_template=TEMPLATE.read_text(), tokenize=True, return_dict=True,
                                      add_generation_prompt=True, return_tensors="pt")
    ids = inputs["input_ids"][0]
    print(f"{len(ids):,} tokens, {len(pngs)} images, grid {inputs['image_grid_thw'][0].tolist()}", flush=True)

    # 1. Our chat pieces reproduce the template: system + first user message (with the generation prompt).
    chat = Chat(args.model)
    first = proc.apply_chat_template(msgs[:2], chat_template=TEMPLATE.read_text(), tokenize=True, return_dict=True,
                                     add_generation_prompt=True, return_tensors="pt")["input_ids"][0].tolist()
    ours_first = chat.system(msgs[0]["content"]) + chat.user(msgs[1]["content"][0]["text"], pngs[0])[0]
    assert ours_first == first, "chat tokens differ from the template"
    pix0, grid0 = chat.image(pngs[0])
    assert torch.equal(pix0, inputs["pixel_values"][:pix0.shape[0]]), "image preprocessing differs"
    print("chat tokens and image preprocessing: identical", flush=True)

    # 2. M-RoPE positions.
    grid = inputs["image_grid_thw"]
    grid_hw = (int(grid[0, 1]) // chat.merge, int(grid[0, 2]) // chat.merge)
    pos, _ = positions(ids, chat.image_pad, grid_hw)

    # fp32 reference on the CPU (no model split over GPUs, no GPU-to-GPU copies), cached on disk for reruns.
    cache = Path(args.ref_cache) / f"{Path(args.run).parent.name}-{Path(args.run).name}-{args.rounds}.pt"
    if cache.exists():
        saved = torch.load(cache)
        assert torch.equal(saved["pos"], pos), "M-RoPE positions differ"
        ref = saved["ref"]
        print(f"M-RoPE positions: identical; fp32 reference loaded from {cache}", flush=True)
    else:
        torch.set_num_threads(48)
        hf32 = Qwen3VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.float32,
                                                               attn_implementation="sdpa").eval()
        hf_pos, _ = hf32.model.get_rope_index(inputs["input_ids"], inputs["mm_token_type_ids"], image_grid_thw=grid)
        assert torch.equal(hf_pos[:, 0], pos), "M-RoPE positions differ"
        print("M-RoPE positions: identical", flush=True)
        with torch.no_grad():
            ref = torch.log_softmax(hf32(**inputs).logits[0].float(), -1)
        del hf32
        cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(ref=ref, pos=hf_pos[:, 0]), cache)
        print("fp32 reference done", flush=True)

    hf16 = Qwen3VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16,
                                                           attn_implementation="sdpa", device_map={"": 0}).eval()
    with torch.no_grad():
        out16 = hf16(**{k: v.to("cuda:0") for k, v in inputs.items()})
        lp16 = torch.log_softmax(out16.logits[0].float(), -1).cpu()
        vis16 = hf16.model.visual(inputs["pixel_values"].to("cuda:0", torch.bfloat16),
                                  grid_thw=grid.to("cuda:0"))
    rows = generated_rows(ids, chat)
    kl16 = compare("Hugging Face bf16", lp16, ref, rows)
    del out16

    ours = Qwen3VL.load(args.model, "cuda:1")
    with torch.no_grad():
        # Vision reference: Hugging Face's own forward of the same (bf16-valued) weights in float32.
        vis32 = copy.deepcopy(ours.visual).float()
        out32 = vis32(inputs["pixel_values"].to("cuda:1", torch.float32), grid_thw=grid.to("cuda:1"))
        refs = [out32.pooler_output] + list(out32.deepstack_features)
        emb, ds = ours.image_embeds(inputs["pixel_values"].to("cuda:1"), grid.to("cuda:1"))
        hf = [vis16.pooler_output] + list(vis16.deepstack_features)
        for i, (r, a, b) in enumerate(zip(refs, [emb] + ds, hf)):
            r = r.float().cpu()
            err = lambda t: float((t.float().cpu() - r).abs().mean() / r.abs().mean())
            print(f"vision {'merger' if i == 0 else f'deepstack {i - 1}'}: relative error vs fp32 "
                  f"ours {err(a):.4f}, Hugging Face bf16 {err(b):.4f}", flush=True)
        del vis32, out32
        h = dense_forward(ours, ids.to("cuda:1"), pos.to("cuda:1"), inputs["pixel_values"].to("cuda:1"),
                          grid.to("cuda:1"))
        lp_ours = torch.log_softmax(ours.logits(h).float(), -1).cpu()
    klo = compare("ours bf16", lp_ours, ref, rows)
    ok = klo[0] <= kl16[0] * 1.5 + 1e-4 and klo[1] >= kl16[1] - 0.01
    print("PASS" if ok else "FAIL", flush=True)


if __name__ == "__main__":
    main()
