"""Closed-loop evaluation with post-decision privileged diagnostics."""

import argparse
from pathlib import Path
import json
from collections import Counter
import numpy as np
from .tasks import decide, FLAGS, image_of
from .bc import initial, sequences, serialization
from .collect import SPLITS
from craftax.craftax_env import make_craftax_env_from_name
from PIL import Image
import jax
import jax.numpy as jnp


def evaluate(kind, directory, mode):
    state = initial(kind, 7)
    state = serialization.from_bytes(state, (directory / "state.msgpack").read_bytes())

    @jax.jit
    def predict(rgb, prev, task, stage, hidden):
        return state.apply_fn(state.params, rgb, prev, task, stage, hidden)

    losses = []
    correct = Counter()
    total = Counter()
    for ep in sequences("dev"):
        if ep["paired"][0]:
            continue
        h = jnp.zeros((1, 128))
        for i, a in enumerate(ep["action"]):
            stage = int(ep["label_stage"][i])
            supplied = int(ep["label_stage"][i - i % 4]) if kind == "expert" else 0
            logits, h = predict(
                ep["rgb"][i : i + 1],
                ep["previous"][i : i + 1],
                ep["task"][i : i + 1],
                np.array([supplied]),
                h,
            )
            lp = np.asarray(logits)[0]
            losses.append(np.logaddexp.reduce(lp) - lp[a])
            correct[stage] += int(lp.argmax() == a)
            total[stage] += 1
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    render = jax.jit(env.get_obs)
    records = []
    saved_failures = 0
    for seed in SPLITS["dev"]:
        for task, paired in [(0, False), (1, False), (0, True)]:
            key, reset = jax.random.split(jax.random.key(seed))
            obs, s = env.reset(reset, env.default_params)
            if paired:
                s = s.replace(inventory=s.inventory.replace(wood=np.int32(3)))
                obs = render(s)
            prev = supplied = 0
            h = jnp.zeros((1, 128))
            turns, frames = [], []
            for t in range(72 if task else 32):
                stage, label = decide(s, task)
                if kind == "expert" and t % 4 == 0:
                    if mode == "oracle":
                        supplied = stage
                    elif mode == "constant":
                        supplied = 5 if task else 2
                    else:
                        recipe = [0, 0, 1, 2, 3, 4, 5] if task else [0, 0, 1, 2]
                        supplied = recipe[min(t // 4, len(recipe) - 1)]
                im = image_of(obs)
                lp, h = predict(
                    np.asarray(im)[None],
                    np.array([prev]),
                    np.array([task]),
                    np.array([supplied]),
                    h,
                )
                prev = int(lp.argmax())
                key, sk = jax.random.split(key)
                pos = np.asarray(s.player_position).tolist()
                obs, s, _, done, _ = env.step(sk, s, prev, env.default_params)
                flags = np.asarray(s.achievements)[[f.value for f in FLAGS]]
                turns.append([prev, label.value, stage, supplied, pos, flags.tolist()])
                if saved_failures < 5 and task == 0 and not paired:
                    frames.append(im.resize((189, 189), Image.Resampling.NEAREST))
                success = bool(flags[4 if task else 2])
                if success or bool(done):
                    break
            records.append(
                dict(
                    seed=seed,
                    task=task,
                    paired=paired,
                    success=success,
                    steps=t + 1,
                    flags=flags.tolist(),
                    turns=turns,
                )
            )
            if frames and not success:
                saved_failures += 1
                frames[0].save(
                    directory / f"{mode}-{seed}.gif",
                    save_all=True,
                    append_images=frames[1:],
                    duration=160,
                    loop=0,
                )
    report = dict(
        kind=kind,
        mode=mode,
        dev_loss=float(np.mean(losses)),
        dev_correct=correct,
        dev_total=total,
        turn_columns=[
            "action",
            "teacher_action",
            "teacher_stage",
            "supplied",
            "position",
            "post_flags",
        ],
        episodes=records,
    )
    (directory / f"eval-{mode}.json").write_text(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kind", default="cnn", choices=["cnn", "gru", "expert"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--mode", default="ordinary", choices=["ordinary", "oracle", "recipe", "constant"]
    )
    args = p.parse_args()
    evaluate(args.kind, args.out, args.mode)
