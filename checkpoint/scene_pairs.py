"""Teacher-verified one-wood scenes before and after native placement."""

import hashlib
import json

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name

from .bc import ROOT, initial, serialization, shards
from .paired_decision import fit_planner, select, with_wood
from .tasks import Action, FLAGS, decide, image_of


def features(rgb, prev):
    # Tile colors retain spatial layout. Keep all HUD pixels for digit detail.
    rgb = rgb.reshape(-1, 63, 63, 3).astype(np.float32) / 255
    tiles = rgb.reshape(-1, 9, 7, 9, 7, 3).mean(axis=(2, 4))
    return np.column_stack(
        [
            tiles.reshape(len(rgb), -1),
            rgb[:, 49::2, ::2].reshape(len(rgb), -1),
            np.eye(17, dtype=np.float32)[np.atleast_1d(prev)] * 4,
            np.ones(len(rgb), np.float32),
        ]
    )


def train():
    xs, ys = [], []
    for data in shards("train"):
        # The decisions in this experiment all use the wooden-tool goal.
        mask = data["task"] == 0
        xs.append(features(data["rgb"][mask], data["previous"][mask]))
        ys.extend(data["label_stage"][mask])
    x = np.concatenate(xs)
    y = np.eye(6, dtype=np.float32)[ys]
    weights = 1 / np.maximum(y.sum(0), 1)
    w = (y @ weights) * (len(y) / np.count_nonzero(y.sum(0)))
    gram = x.T @ (x * w[:, None])
    gram.flat[:: len(gram) + 1] += 1
    return np.linalg.solve(gram, x.T @ (y * w[:, None]))


def scenes(env, reset, key):
    state = with_wood(reset, 3)
    for _ in range(16):
        stage, action = decide(state, 0)
        assert stage == 1
        key, sk = jax.random.split(key)
        _, after, _, done, _ = env.step(sk, state, action.value, env.default_params)
        if after.achievements[FLAGS[1].value]:
            assert action == Action.PLACE_TABLE and int(after.inventory.wood) == 1
            assert decide(after, 0) == (2, Action.MAKE_WOOD_PICKAXE)
            _, test, _, _, _ = env.step(
                sk, after, Action.MAKE_WOOD_PICKAXE.value, env.default_params
            )
            assert test.achievements[FLAGS[2].value]
            before = with_wood(reset, 1)
            assert decide(before, 0)[0] == 0
            return [(before, Action.NOOP.value), (after, action.value)]
        if done:
            break
        state = after
    raise RuntimeError("Teacher failed to place")


def main():
    inventory = fit_planner()
    weights = train()
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    render = jax.jit(env.get_obs)
    expert = serialization.from_bytes(
        initial("gated-expert", 7),
        (ROOT / "jobs/gated-expert/state.msgpack").read_bytes(),
    )

    @jax.jit
    def act(rgb, prev, stage):
        logits, _ = expert.apply_fn(
            expert.params,
            rgb[None],
            jnp.array([prev]),
            jnp.array([0]),
            jnp.array([stage]),
            jnp.zeros((1, 128)),
        )
        return logits.argmax()

    results = []
    for seed in range(3000, 3020):
        key, rk = jax.random.split(jax.random.key(seed))
        _, reset = env.reset(rk, env.default_params)
        for start, previous in scenes(env, reset, key):
            for name in ["inventory", "scene"]:
                state, rng, prev = start, key, previous
                turns = []
                for _ in range(32):
                    rgb = np.asarray(image_of(render(state)))
                    stage = (
                        select(inventory, rgb)
                        if name == "inventory"
                        else int((features(rgb, prev) @ weights).argmax())
                    )
                    action = int(act(rgb, prev, stage))
                    turns.append(
                        dict(
                            rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
                            prev=prev,
                            teacher=decide(state, 0)[0],
                            stage=stage,
                            action=action,
                        )
                    )
                    rng, sk = jax.random.split(rng)
                    _, state, _, done, _ = env.step(
                        sk, state, action, env.default_params
                    )
                    prev = action
                    if done or state.achievements[FLAGS[2].value]:
                        break
                results.append(
                    dict(
                        seed=seed,
                        model=name,
                        wood=int(start.inventory.wood),
                        turns=turns,
                        success=bool(state.achievements[FLAGS[2].value]),
                    )
                )
    (ROOT / "metrics/scene-pairs.json").write_text(json.dumps(results))


if __name__ == "__main__":
    main()
