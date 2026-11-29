"""Trace greedy list generation using the pinned processor and model."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

from .bc import ROOT
from .decision_audit import OUT, digest
from .planner import MODEL, MODEL_REVISION, Planner
from .token_audit import LIST_PROMPT, stop
from .wood_inputs import read_count

PLAN_PROMPT = (
    "Make a wooden pickaxe. Write the remaining Craftax steps in execution order. "
    "Use short verb phrases separated by semicolons. Start with the step needed in this scene."
)


def main(out):
    model = Planner()
    templates = np.load(ROOT / "metrics/wood-templates.npy").astype(np.float32)
    (out / "generation-config.json").write_text(
        json.dumps(model.net.generation_config.to_dict(), indent=2)
    )
    with (out / "raw.jsonl").open("x", buffering=1) as log:
        for scene in ("reset0", "reset3", "before", "post", "post-noop"):
            path = OUT / "dev" / f"3008-{scene}.png"
            image = Image.open(path).convert("RGB")
            image.save(out / path.name)
            readout = f" Current inventory: {read_count(image, templates)} wood."
            for name, text, cap in (
                ("native", LIST_PROMPT, 20),
                ("baseline", LIST_PROMPT + readout, 20),
                ("longer", LIST_PROMPT + readout, 64),
                ("concrete", PLAN_PROMPT + readout, 64),
                (
                    "copy_control",
                    "Repeat this text exactly: collect wood; place table; craft wooden pickaxe.",
                    64,
                ),
            ):
                chat = model.processor.apply_chat_template(
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image"},
                                {"type": "text", "text": text},
                            ],
                        }
                    ],
                    add_generation_prompt=True,
                )
                inputs = model.prompt(image, text)
                prompt_ids = inputs.input_ids[0].tolist()
                model.torch.cuda.synchronize()
                start = perf_counter()
                with model.torch.inference_mode():
                    output = model.net.generate(
                        **inputs, max_new_tokens=cap, do_sample=False
                    )
                ids = output[0, len(prompt_ids) :].tolist()
                assert output[0, : len(prompt_ids)].tolist() == prompt_ids
                row = {
                    "scene": scene,
                    "image": path.name,
                    "rgb": digest(image.tobytes()),
                    "model": MODEL,
                    "revision": MODEL_REVISION,
                    "name": name,
                    "chat": chat,
                    "prompt_ids": prompt_ids,
                    "max_new_tokens": cap,
                    "do_sample": False,
                    "ids": ids,
                    "raw": model.tokenizer.decode(ids, skip_special_tokens=False),
                    "text": model.tokenizer.decode(ids, skip_special_tokens=True),
                    "eos": stop(model, ids[-1]),
                    "seconds": perf_counter() - start,
                }
                print(json.dumps(row), file=log)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
