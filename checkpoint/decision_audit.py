"""Reproduce cached logits and keep the original weights identifiable."""

import hashlib
import json
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from PIL import Image
from transformers import AutoProcessor

from .bc import ROOT, initial, serialization, shards
from .planner import GOALS, MODEL, MODEL_REVISION
from .tasks import STAGES, Action

OUT = ROOT / "metrics/decision-audit"
CNN = ROOT / "jobs/cnn/state.msgpack"
W = ROOT / "metrics/partial-plan/projection.npy"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2))


def controller(path=CNN):
    return serialization.from_bytes(initial("cnn", 7), path.read_bytes())


def scores(net, rgb, prev, task=0):
    logits, _ = net.apply_fn(
        net.params,
        np.asarray(rgb)[None],
        jnp.array([prev]),
        jnp.array([task]),
        jnp.array([task]),
        jnp.zeros((1, 128)),
    )
    return np.asarray(logits[0])


def top(values):
    return [
        [Action(int(i)).name, float(values[i])]
        for i in np.argsort(-values, kind="stable")[:3]
    ]


def main():
    OUT.mkdir(exist_ok=True)
    cnn = controller()
    w = np.load(W)
    proc = AutoProcessor.from_pretrained(".runtime/smol")
    cache = ROOT / "jobs/t4-3/results/prefix/prefix-000128.npz"
    d = np.load(cache)
    # Choose a nonempty cached prefix that changes the first action.
    for i in range(len(d["rgb"])):
        seed, tick, task, prev, action, n = [
            int(d[k][i])
            for k in ("seed", "tick", "task", "prev", "action", "prefix_length")
        ]
        rgb = d["rgb"][i]
        base = scores(cnn, rgb, prev, task)
        h = d["hidden"][i].astype(np.float32)
        delta = h @ w
        if n and base.argmax() != (base + delta).argmax():
            break
    else:
        raise ValueError("No switching example")
    stage = None
    for data in shards("train"):
        idx = np.flatnonzero(
            (data["seed"] == seed) & (data["tick"] == tick) & (data["task"] == task)
        )
        if len(idx):
            k = idx.item()
            np.testing.assert_array_equal(data["rgb"][k], rgb)
            stage = STAGES[data["label_stage"][k]]
            break
    assert stage
    ids = proc.tokenizer.encode(stage, add_special_tokens=False)[:n]
    reload = scores(controller(), rgb, prev, task)
    zero = base + h @ np.zeros_like(w)
    np.testing.assert_allclose(reload, base, atol=1e-6, rtol=0)
    np.testing.assert_array_equal(zero, base)
    img = Image.fromarray(rgb)
    img.save(OUT / "cached.png")
    pixels = proc.image_processor(img, return_tensors="np")["pixel_values"]
    save(
        OUT / "cached-decision.json",
        {
            "command": ".venv/bin/python -m checkpoint.decision_audit",
            "seed": seed,
            "tick": tick,
            "task": task,
            "goal": GOALS[task],
            "previous": Action(prev).name,
            "teacher": Action(action).name,
            "cache": str(cache.relative_to(ROOT)),
            "cache_sha256": digest(cache.read_bytes()),
            "index": i,
            "rgb_file": "cached.png",
            "rgb_sha256": digest(rgb.tobytes()),
            "image_tensor_shape": list(pixels.shape),
            "model": MODEL,
            "revision": MODEL_REVISION,
            "processor": proc.__class__.__name__,
            "processor_revision": MODEL_REVISION,
            "initial_list_prompt": GOALS[task] + " Give a short list of subgoals.",
            "prefix_prompt_template": GOALS[task]
            + " Planned subgoals: {generated_list}. Begin the current instruction.",
            "generated_list": None,
            "teacher_stage": stage,
            "prefix_origin": "teacher",
            "ids": ids,
            "pieces": [proc.tokenizer.decode([v]) for v in ids],
            "last_consumed_id": ids[-1],
            "layer": "hidden_states[-1]",
            "prefix_index": n,
            "hidden_shape": list(h.shape),
            "hidden_sha256": digest(d["hidden"][i].tobytes()),
            "projection_shape": list(w.shape),
            "correction_shape": list(delta.shape),
            "cnn_sha256": digest(CNN.read_bytes()),
            "projection_sha256": digest(W.read_bytes()),
            "base": base.tolist(),
            "correction": delta.tolist(),
            "combined": (base + delta).tolist(),
            "base_top3": top(base),
            "combined_top3": top(base + delta),
            "dispatch": top(base + delta)[0][0],
            "zeroed": zero.tolist(),
            "reload_max_abs": float(np.abs(reload - base).max()),
            "zero_max_abs": float(np.abs(zero - base).max()),
        },
    )
    meta = Path(".runtime/smol")
    save(
        OUT / "processor.json",
        {
            "id": MODEL,
            "revision": MODEL_REVISION,
            "config": json.loads((meta / "config.json").read_text()),
            "processor": proc.__class__.__name__,
            "image_processor": proc.image_processor.__class__.__name__,
            "files": {
                p.name: digest(p.read_bytes())
                for p in meta.iterdir()
                if p.suffix in (".json", ".txt")
            },
        },
    )
    print(seed, tick, stage, ids, top(base), top(base + delta))


if __name__ == "__main__":
    main()
