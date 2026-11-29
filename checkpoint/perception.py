"""Choose development probes before model inference; ground each label in the renderer viewport."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from .tasks import BlockType, FLAGS, decide, image_of
from .collect import SPLITS
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.constants import OBS_DIM
import jax
import numpy as np

QUESTIONS = {
    "tree": ("Is a tree visible in the game world? Answer yes or no.", ["yes", "no"]),
    "table": (
        "Is a crafting table visible in the game world? Answer yes or no.",
        ["yes", "no"],
    ),
    "wood": (
        "How much wood is in the inventory? Answer with one digit.",
        list("01234"),
    ),
}


def collect(out):
    out.mkdir(parents=True, exist_ok=False)
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    render = jax.jit(env.get_obs)
    candidates = defaultdict(list)
    for seed in SPLITS["dev"]:
        key, rk = jax.random.split(jax.random.key(seed))
        obs, s = env.reset(rk, env.default_params)
        if seed < 3008:
            for wood in (0, 3):
                paired = s.replace(inventory=s.inventory.replace(wood=np.int32(wood)))
                candidates["wood", str(wood)].append(
                    (seed, 0, image_of(render(paired)))
                )
        seen = set()
        for t in range(72):
            y, x = map(int, s.player_position)
            dy, dx = [d // 2 for d in OBS_DIM]
            grid = np.asarray(s.map)[y - dy : y + dy + 1, x - dx : x + dx + 1]
            for name, block in [
                ("tree", BlockType.TREE),
                ("table", BlockType.CRAFTING_TABLE),
            ]:
                answer = "yes" if np.any(grid == block.value) else "no"
                if (name, answer) not in seen:
                    candidates[name, answer].append((seed, t, image_of(obs)))
                    seen.add((name, answer))
            _, a = decide(s, 1)
            key, sk = jax.random.split(key)
            obs, s, _, done, _ = env.step(sk, s, a.value, env.default_params)
            if bool(done) or bool(s.achievements[FLAGS[-1].value]):
                break
    rows = []
    for (name, answer), examples in sorted(candidates.items()):
        for seed, t, img in examples[:8]:
            filename = f"{len(rows):03}.png"
            img.save(out / filename)
            rows.append(
                dict(probe=name, answer=answer, seed=seed, tick=t, file=filename)
            )
    (out / "labels.json").write_text(json.dumps(rows, indent=1))


def score(planner, inputs, out):
    out.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    rows = []
    for item in json.loads((inputs / "labels.json").read_text()):
        prompt, choices = QUESTIONS[item["probe"]]
        with Image.open(inputs / item["file"]) as img:
            logits = planner.choice_scores(img, prompt, choices)
        prediction = choices[int(np.argmax(logits))]
        rows.append(
            dict(
                **item,
                choices=choices,
                log_scores=logits,
                prediction=prediction,
                correct=prediction == item["answer"],
            )
        )
    (out / "perception.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    collect(p.parse_args().out)
