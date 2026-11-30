"""Image-only tests use independent prompts for count and stage."""

import json
from collections import Counter

import numpy as np
from PIL import Image

from .decision_audit import OUT, digest, save
from .decision_study import COUNT, QUESTION
from .tasks import STAGES

PIXEL = ("native", "enlarged", "full_with_hud", "native16")
RULE = " A crafting table costs two wood. A wooden pickaxe costs one wood and requires a nearby crafting table."


def views(folder, seed, wood):
    img = Image.open(folder / f"{seed}-reset{wood}.png").convert("RGB")
    nearest = Image.Resampling.NEAREST
    crop = img.crop((0, 49, 63, 63)).resize((504, 112), nearest)
    combined = Image.new("RGB", (504, 364))
    combined.paste(img.resize((252, 252), nearest), (126, 0))
    combined.paste(crop, (0, 252))
    return {
        "native": img,
        "enlarged": img.resize((504, 504), nearest),
        "hud": crop,
        "full_with_hud": combined,
        "native16": Image.open(folder / f"{seed}-reset{wood}-16px.png"),
        "given": img,
        "rule": img,
    }


def inspect():
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(".runtime/smol").image_processor
    out = OUT / "views"
    out.mkdir(exist_ok=True)
    rows = []
    for wood in (0, 3):
        for name, img in views(OUT / "dev", 3000, wood).items():
            if name in ("given", "rule"):
                continue
            batch = proc(img, return_tensors="np")
            x = batch["pixel_values"]
            if name == "native":
                base = x
            mask = batch["pixel_attention_mask"][0, -1]
            y, z = np.where(mask)
            rgb = np.uint8(
                np.rint((x[0, -1].transpose(1, 2, 0) * 0.5 + 0.5).clip(0, 1) * 255)
            )
            img.save(out / f"{wood}-{name}-input.png")
            Image.fromarray(rgb).crop(
                (z.min(), y.min(), z.max() + 1, y.max() + 1)
            ).save(out / f"{wood}-{name}-processed.png")
            rows.append(
                {
                    "wood": wood,
                    "name": name,
                    "source": img.size,
                    "shape": x.shape,
                    "sha": digest(x.tobytes()),
                    "mean_abs_diff_native": float(np.abs(x - base).mean())
                    if x.shape == base.shape
                    else None,
                }
            )
    save(out / "tensors.json", rows)


def trials(model, out, folder, seeds, names, split):
    data = []
    with (out / f"image-{split}.jsonl").open("x", buffering=1) as log:
        for seed in seeds:
            for wood in (0, 3):
                imgs = views(folder, seed, wood)
                for name in names:
                    img = imgs[name]
                    for q in ("count", "stage"):
                        if (
                            q == "count"
                            and name in ("full_with_hud", "given", "rule")
                            or q == "stage"
                            and name == "hud"
                        ):
                            continue
                        prompt, choices = (
                            (COUNT, ["0", "3"]) if q == "count" else (QUESTION, STAGES)
                        )
                        if name in ("given", "rule"):
                            prompt += f". Current inventory: {wood} wood."
                        if name == "rule":
                            prompt += RULE
                        values = model.choice_scores(img, prompt, choices)
                        pred = choices[int(np.argmax(values))]
                        target = str(wood) if q == "count" else STAGES[int(wood == 3)]
                        row = {
                            "seed": seed,
                            "wood": wood,
                            "view": name,
                            "query": q,
                            "prompt": prompt,
                            "choices": choices,
                            "scores": values,
                            "prediction": pred,
                            "target": target,
                            "correct": pred == target,
                        }
                        print(json.dumps(row), file=log)
                        data.append(row)
    summary = {}
    for name in names:
        stats = {}
        for q in ("count", "stage"):
            rows = [r for r in data if r["view"] == name and r["query"] == q]
            if rows:
                good = Counter(r["seed"] for r in rows if r["correct"])
                stats[q] = {
                    "zero": sum(r["correct"] for r in rows if r["wood"] == 0),
                    "three": sum(r["correct"] for r in rows if r["wood"] == 3),
                    "pairs": sum(v == 2 for v in good.values()),
                    "wrong": Counter(r["prediction"] for r in rows if not r["correct"]),
                }
        summary[name] = stats
    save(out / f"image-{split}-summary.json", summary)
    return summary


if __name__ == "__main__":
    inspect()
