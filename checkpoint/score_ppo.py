"""Score an A-trained PPO checkpoint greedily on development maps, including B transfer."""

import argparse
import json
from pathlib import Path
from .tasks import FLAGS, image_of
from .collect import SPLITS
from .ppo import ActorCritic
from craftax.craftax_env import make_craftax_env_from_name
from flax import serialization
import jax
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    raw = serialization.msgpack_restore((args.out / "runner.msgpack").read_bytes())
    weights = raw["0"]["params"]
    net = ActorCritic()

    @jax.jit
    def predict(rgb):
        return net.apply(weights, rgb[None])[0].argmax()

    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    episodes = []
    for seed in SPLITS["dev"]:
        for task in [0, 1]:
            key, rk = jax.random.split(jax.random.key(seed))
            obs, s = env.reset(rk, env.default_params)
            for t in range(72 if task else 32):
                a = predict(np.asarray(image_of(obs)))
                key, sk = jax.random.split(key)
                obs, s, _, done, _ = env.step(sk, s, a, env.default_params)
                flags = np.asarray(s.achievements)[[f.value for f in FLAGS]]
                if bool(done) or flags[4 if task else 2]:
                    break
            episodes.append(
                dict(
                    seed=seed,
                    task=task,
                    paired=False,
                    transfer=bool(task),
                    steps=t + 1,
                    flags=flags.tolist(),
                    success=bool(flags[4 if task else 2]),
                )
            )
    (args.out / "eval-ordinary.json").write_text(json.dumps(dict(episodes=episodes)))


if __name__ == "__main__":
    main()
