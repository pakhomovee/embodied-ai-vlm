"""Fine-tune the saved expert on both instructions from matched training scenes."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import optax
from craftax.craftax_env import make_craftax_env_from_name

from .bc import ROOT, initial, serialization, shards
from .collect import SPLITS
from .paired_decision import with_wood
from .tasks import FLAGS, decide, image_of


def main(gated=False):
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    render = jax.jit(env.get_obs)
    rows = []
    for seed in SPLITS["train"]:
        key, rk = jax.random.split(jax.random.key(seed))
        _, reset = env.reset(rk, env.default_params)
        for instruction in (0, 1):
            state, rng, previous = with_wood(reset, 3), key, 0
            for _ in range(16):
                _, action = decide(
                    with_wood(state, 0) if instruction == 0 else state, 0
                )
                rows.append(
                    (
                        np.asarray(image_of(render(state))),
                        previous,
                        0,
                        instruction,
                        action.value,
                    )
                )
                rng, sk = jax.random.split(rng)
                _, state, _, done, _ = env.step(
                    sk, state, action.value, env.default_params
                )
                if done or state.achievements[FLAGS[instruction].value]:
                    break
                previous = action.value
    rng = np.random.default_rng(7)

    def arrays(rows):
        return list(map(np.asarray, zip(*rows)))

    paired = arrays(rows)
    keys = ["rgb", "previous", "task", "label_stage", "action"]
    original = list(shards("train"))
    replay = [np.concatenate([d[k] for d in original]) for k in keys]
    state = serialization.from_bytes(
        initial("expert", 7), (ROOT / "jobs/expert/state.msgpack").read_bytes()
    )

    if gated:
        # The six residual heads start at zero, preserving the pretrained logits.
        fresh = initial("gated-expert", 7)
        state = fresh.replace(
            params={"params": {**fresh.params["params"], **state.params["params"]}}
        )

    @jax.jit
    def step(state, batch):
        def loss(params):
            logits, _ = state.apply_fn(params, *batch[:-1], jnp.zeros((64, 128)))
            return optax.softmax_cross_entropy_with_integer_labels(
                logits, batch[-1]
            ).mean()

        return state.apply_gradients(grads=jax.grad(loss)(state.params))

    for _ in range(300):
        indices = np.concatenate(
            [rng.choice(np.flatnonzero(paired[3] == i), 24) for i in (0, 1)]
        )
        other = rng.integers(len(replay[0]), size=16)
        state = step(
            state,
            [np.concatenate([a[indices], b[other]]) for a, b in zip(paired, replay)],
        )
    name = "gated-expert" if gated else "paired-expert"
    out = ROOT / "jobs" / name
    out.mkdir(exist_ok=True)
    (out / "state.msgpack").write_bytes(serialization.to_bytes(state))
    (out / "train.json").write_text(
        json.dumps(
            {"paired_examples": len(rows), "updates": 300, "seeds": SPLITS["train"]}
        )
    )
    from .paired_decision import run

    run(name)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--gated", action="store_true")
    main(parser.parse_args().gated)
