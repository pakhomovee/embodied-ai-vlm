"""One CPU process. Commit the manifest separately from the compressed RGB shards."""

import argparse
import hashlib
import json
import resource
import shutil
from pathlib import Path
from .tasks import Action, FLAGS, decide, image_of
import jax
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name

ROOT = Path(__file__).parent
SPLITS = {
    "train": list(range(2000, 2200)),
    "dev": list(range(3000, 3020)),
    "final": list(range(4000, 4040)),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["train", "dev"], required=True)
    args = parser.parse_args()
    split = args.split
    out = ROOT / "data" / split
    out.mkdir(parents=True, exist_ok=False)
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    assert env.num_actions == len(Action) == 17
    rows, episodes, manifest = [], [], []

    def flush():
        if not rows:
            return
        file = out / f"{len(manifest):03}.npz"
        names = [
            "rgb",
            "previous",
            "task",
            "action",
            "label_stage",
            "seed",
            "tick",
            "end",
            "paired",
        ]
        np.savez_compressed(file, **dict(zip(names, map(np.asarray, zip(*rows)))))
        manifest.append(
            dict(
                path=str(file.relative_to(ROOT)),
                bytes=file.stat().st_size,
                sha256=hashlib.file_digest(file.open("rb"), "sha256").hexdigest(),
                transitions=len(rows),
            )
        )
        rows.clear()

    render = jax.jit(env.get_obs)
    for seed in SPLITS[split]:
        for task, paired in [(0, False), (1, False)] + (
            [(0, True)] if split == "dev" else []
        ):
            key, reset = jax.random.split(jax.random.key(seed))
            obs, state = env.reset(reset, env.default_params)
            if paired:
                original = np.asarray(image_of(obs))
                state = state.replace(
                    inventory=state.inventory.replace(wood=np.int32(3))
                )
                obs = render(state)
                assert np.any(original != np.asarray(image_of(obs)))
            prev = 0
            for tick in range(160):
                stage, action = decide(state, task)
                rgb = np.asarray(image_of(obs))
                key, step = jax.random.split(key)
                obs, state, _, done, _ = env.step(
                    step, state, action.value, env.default_params
                )
                flags = np.asarray(state.achievements)[[f.value for f in FLAGS]]
                success = bool(flags[4 if task else 2])
                end = success or bool(done) or tick == 159
                rows.append(
                    (rgb, prev, task, action.value, stage, seed, tick, end, paired)
                )
                prev = action.value
                if len(rows) == 2048:
                    flush()
                if end:
                    episodes.append(
                        dict(
                            seed=seed,
                            task=task,
                            paired=paired,
                            steps=tick + 1,
                            flags=flags.tolist(),
                            success=success,
                        )
                    )
                    break
    flush()
    report = dict(
        episodes=episodes,
        shards=manifest,
        peak_rss_kib=resource.getrusage(0).ru_maxrss,
        free_bytes=shutil.disk_usage(out).free,
    )
    (ROOT / "metrics" / f"{split}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
