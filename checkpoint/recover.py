"""Matched fine-tuning on teacher-only versus learner-visited training states."""

import argparse
import json
import time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from .bc import initial, serialization, update, KEYS, ROOT
from .tasks import decide, image_of, FLAGS
from craftax.craftax_env import make_craftax_env_from_name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=ROOT / "jobs/cnn")
    p.add_argument("--out", type=Path, default=ROOT / "jobs")
    args = p.parse_args()
    base = serialization.from_bytes(
        initial("cnn", 7), (args.source / "state.msgpack").read_bytes()
    )

    @jax.jit
    def infer(rgb, prev, task):
        return base.apply_fn(base.params, rgb, prev, task, task, jnp.zeros((1, 128)))[
            0
        ].argmax()

    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    rng = np.random.default_rng(941)
    control = {k: [] for k in KEYS}
    recovery = {k: [] for k in KEYS}
    for seed in range(2000, 2064):
        for task in range(2):
            # Match goal and map. Sample eight frames per episode in both arms.
            for buffer, teacher_rollout in [(control, True), (recovery, False)]:
                key, rk = jax.random.split(jax.random.key(seed))
                obs, s = env.reset(rk, env.default_params)
                prev = 0
                trajectory = []
                for tick in range(72 if task else 32):
                    stage, label = decide(s, task)
                    rgb = np.asarray(image_of(obs))
                    trajectory.append((rgb, prev, task, stage, label.value))
                    prev = (
                        label.value
                        if teacher_rollout
                        else int(infer(rgb[None], np.array([prev]), np.array([task])))
                    )
                    key, sk = jax.random.split(key)
                    obs, s, _, done, _ = env.step(sk, s, prev, env.default_params)
                    if bool(done) or bool(
                        s.achievements[FLAGS[4 if task else 2].value]
                    ):
                        break
                for idx in rng.choice(len(trajectory), 8, replace=len(trajectory) < 8):
                    for k, v in zip(KEYS, trajectory[idx]):
                        buffer[k].append(v)
    for name, buffer in [("control", control), ("recovery", recovery)]:
        out = args.out / name
        out.mkdir(parents=True, exist_ok=False)
        b = {k: np.asarray(v) for k, v in buffer.items()}
        np.savez_compressed(out / "examples.npz", **b)
        rng = np.random.default_rng(781)
        state = base
        start = time.monotonic()
        for epoch in range(4):
            for idx in np.array_split(rng.permutation(len(b["action"])), 16):
                state, loss, _ = update(
                    state,
                    [b[k][idx][None] for k in KEYS],
                    jnp.zeros((64, 128)),
                    np.ones((1, 64)),
                )
        (out / "state.msgpack").write_bytes(serialization.to_bytes(state))
        (out / "train.json").write_text(
            json.dumps(
                dict(
                    examples=1024,
                    extra_updates=64,
                    epochs=4,
                    seconds=time.monotonic() - start,
                    final_minibatch_loss=float(loss),
                )
            )
        )


if __name__ == "__main__":
    main()
