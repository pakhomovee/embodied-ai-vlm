"""Matched ordinary-start B demonstrations with and without reserving finishing wood."""

import json
import time
import numpy as np
import jax
import jax.numpy as jnp
from craftax.craftax_env import make_craftax_env_from_name
from .tasks import decide, image_of, FLAGS
from .bc import ROOT, shards, KEYS, initial, serialization, update


def main():
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    base = serialization.from_bytes(
        initial("cnn", 7), (ROOT / "jobs/cnn/state.msgpack").read_bytes()
    )
    # Identical replay examples and minibatch schedules in both arms.
    replay = []
    rng = np.random.default_rng(773)
    for d in shards("train"):
        for i in rng.choice(len(d["rgb"]), 256, replace=False):
            replay.append(tuple(d[k][i] for k in KEYS))
    assert len(replay) == 1024
    for arm, defer in [("reserve", False), ("defer", True)]:
        out = ROOT / f"jobs/late-wood-{arm}"
        out.mkdir(parents=True, exist_ok=False)
        rng = np.random.default_rng(217)
        fresh = []
        maps = []
        for seed in range(2000, 2128):
            key, rk = jax.random.split(jax.random.key(seed))
            obs, s = env.reset(rk, env.default_params)
            previous = 0
            late = []
            success = False
            for tick in range(160):
                stage, a = decide(s, 1, defer_finishing_wood=defer)
                if bool(s.inventory.wood_pickaxe):
                    late.append(
                        (np.asarray(image_of(obs)), previous, 1, stage, a.value)
                    )
                previous = a.value
                key, sk = jax.random.split(key)
                obs, s, _, done, _ = env.step(sk, s, previous, env.default_params)
                success = bool(s.achievements[FLAGS[-1].value])
                if success or bool(done):
                    break
            if not late:
                raise ValueError(f"No late states on training seed {seed}")
            fresh.extend(
                late[i] for i in rng.choice(len(late), 8, replace=len(late) < 8)
            )
            maps.append(
                dict(
                    seed=seed, success=success, steps=tick + 1, late_decisions=len(late)
                )
            )
        examples = [np.asarray(v) for v in zip(*(replay + fresh))]
        np.savez_compressed(out / "examples.npz", **dict(zip(KEYS, examples)))
        rng = np.random.default_rng(781)
        state = base
        start = time.monotonic()
        for epoch in range(4):
            for idx in np.array_split(rng.permutation(len(examples[0])), 32):
                state, loss, _ = update(
                    state,
                    [a[idx][None] for a in examples],
                    jnp.zeros((64, 128)),
                    np.ones((1, 64)),
                )
        (out / "state.msgpack").write_bytes(serialization.to_bytes(state))
        report = dict(
            maps=maps,
            goal="stone",
            arm=arm,
            replay=1024,
            fresh=1024,
            epochs=4,
            extra_updates=128,
            fresh_stage_counts=np.bincount(examples[3][1024:], minlength=6).tolist(),
            seconds=time.monotonic() - start,
            last_loss=float(loss),
        )
        (out / "train.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
