"""Hold the scene and trained controller fixed while replacing the two-word short prefix."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from PIL import Image

from .decision_audit import OUT, controller, digest, scores
from .schedule_adapter import (
    ScheduledPlanner,
    action_examples,
    decisions,
    emit,
    fit_projection,
    long_prompt,
    rollouts,
    short_prompt,
)
from .schedule_data import DATA, SHORT
from .token_audit import LIST_PROMPT


@torch.no_grad()
def main(out):
    fitted = DATA / "intervention-input"
    rows = [
        json.loads(x) for x in (fitted / "decisions.jsonl").read_text().splitlines()
    ]
    folder = DATA / "confirmation"
    labels = json.loads((folder / "cases.json").read_text())
    model = ScheduledPlanner(Image.open(folder / labels[0]["rgb"]).convert("RGB"))
    # Extend the clipped native baseline on its original audit frames.
    for scene in ("reset0", "reset3", "before", "post", "post-noop"):
        image = Image.open(OUT / "dev" / f"3008-{scene}.png").convert("RGB")
        inputs = model.prompt(image, LIST_PROMPT)
        result = model.net.generate(**inputs, max_new_tokens=64, do_sample=False)
        ids = result[0, inputs.input_ids.shape[1] :].tolist()
        emit(
            out / "native64.jsonl",
            scene=scene,
            rgb=digest(image.tobytes()),
            prompt_ids=inputs.input_ids[0].tolist(),
            ids=ids,
            raw=model.tokenizer.decode(ids, skip_special_tokens=False),
            eos=ids[-1] == model.eos,
        )
    params = model.enable_adapter()
    saved = torch.load(fitted / "lora.pt", map_location="cpu", weights_only=True)
    assert params.keys() == saved.keys()
    for k, v in params.items():
        v.copy_(saved[k])
        v.requires_grad_(False)
    w = np.load(fitted / "projection.npy")
    cnn = controller()
    warm = Image.open(folder / labels[0]["rgb"]).convert("RGB")
    model.greedy(model.see(warm), long_prompt(rows[0]["count"]), 32)
    for label, row in zip(labels, rows, strict=True):
        image = Image.open(folder / label["rgb"]).convert("RGB")
        assert digest(image.tobytes()) == row["rgb"]
        torch.cuda.synchronize()
        start = perf_counter()
        vis = model.see(image)
        torch.cuda.synchronize()
        vision_s = perf_counter() - start
        if row["group"] in ("reset0", "reset3"):
            start = perf_counter()
            ids, _, _ = model.greedy(vis, long_prompt(row["count"]), 32)
            decode_s = perf_counter() - start
            assert ids == row["plan_ids"]
            emit(
                out / "startup.jsonl",
                seed=row["seed"],
                group=row["group"],
                vision_s=vision_s,
                decode_s=decode_s,
                tokens=len(ids),
                plan=row["plan"],
            )
        text = short_prompt(row["count"], row["previous"], row["plan"])
        base = scores(cnn, image, row["previous"])
        ids, vectors, _ = model.greedy(vis, text, 5)
        assert ids == row["short_ids"]
        predicted = [
            int(base.argmax()),
            *[int((base + h @ w).argmax()) for h in vectors[:4]],
        ]
        assert predicted == row["actions"]
        for instruction in SHORT:
            prefix = model.tokens(" " + instruction)
            assert len(prefix) == 2
            h = model.hidden(vis, text, prefix).float().cpu().numpy()
            logits = base + h @ w
            actions = logits.argmax(1).tolist()
            emit(
                out / "intervention.jsonl",
                rgb=row["rgb"],
                seed=row["seed"],
                group=row["group"],
                label_stage=row["stage"],
                instruction=instruction,
                forced_ids=prefix,
                plan=row["plan"],
                generated=row["short"],
                matched=instruction == SHORT[row["stage"]],
                actions=actions,
                correct=[a in row["allowed"] for a in actions],
                allowed=row["allowed"],
                acceptable_margin=[
                    float(max(x[row["allowed"]]) - max(np.delete(x, row["allowed"])))
                    for x in logits
                ],
            )

    # Repeat the frozen projection fit with the second adaptation seed so the
    # confirmation comparison accounts for optimization of both action heads.
    model.remove_adapter()
    dest = out / "frozen91"
    dest.mkdir()
    raw = np.load(DATA / "train.npz")
    train = json.loads((DATA / "segments.json").read_text())
    features = {}
    visuals = []
    for rgb in raw["frames"]:
        sha = digest(rgb.tobytes())
        if sha not in features:
            features[sha] = model.see(Image.fromarray(rgb)).cpu()
        visuals.append(features[sha])
    examples = action_examples(model, train, visuals, raw["base"], dest)
    with torch.enable_grad():
        weight = fit_projection(examples, dest, 91)
    templates = np.load(DATA.parent / "wood-templates.npy").astype(np.float32)
    decisions(model, cnn, weight, templates, dest)
    rollouts(model, cnn, weight, templates, dest, "frozen91")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
