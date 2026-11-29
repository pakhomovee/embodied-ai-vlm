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


def count_features(huds, templates):
    tiles = huds.reshape(-1, 14, 63, 3)[:, :7, 35:42]
    # A small training bank avoids state access at inference.
    distances = np.stack(
        [np.square(tiles - template).mean(axis=(1, 2, 3)) for template in templates],
        axis=1,
    )
    return np.eye(10, dtype=np.float32)[distances.argmin(axis=1)]


def features(rgb, prev, templates=None):
    # Tile colors retain spatial layout. Sample HUD pixels for digit detail.
    rgb = rgb.reshape(-1, 63, 63, 3).astype(np.float32) / 255
    tiles = rgb.reshape(-1, 9, 7, 9, 7, 3).mean(axis=(2, 4))
    return np.column_stack(
        [
            *(
                [count_features(rgb[:, 49:], templates)]
                if templates is not None
                else []
            ),
            tiles.reshape(len(rgb), -1),
            rgb[:, 49::2, ::2].reshape(len(rgb), -1),
            np.eye(17, dtype=np.float32)[np.atleast_1d(prev)] * 4,
            np.ones(len(rgb), np.float32),
        ]
    )


def train(templates):
    xs, ys = [], []
    for data in shards("train"):
        # The decisions in this experiment all use the wooden-tool goal.
        mask = data["task"] == 0
        xs.append(features(data["rgb"][mask], data["previous"][mask], templates))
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


def main(reader=False, matched_previous=False):
    inventory = fit_planner()
    templates = (
        np.load(ROOT / "metrics/wood-templates.npy").astype(np.float32) / 255
        if reader
        else None
    )
    if reader:
        bank, votes = inventory
        bank = np.column_stack([bank, count_features(bank[:, :-1], templates)])
    weights = train(templates)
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
            if matched_previous:
                # Give both scenes the same real previous action.
                probe_key = jax.random.fold_in(key, 1)
                expected = decide(start, 0)[0]
                _, start, _, done, _ = env.step(
                    probe_key, start, Action.NOOP.value, env.default_params
                )
                assert (
                    not done
                    and int(start.inventory.wood) == 1
                    and decide(start, 0)[0] == expected
                )
                previous = Action.NOOP.value
            for name in ["inventory", "scene"]:
                state, rng, prev = start, key, previous
                turns = []
                for _ in range(32):
                    rgb = np.asarray(image_of(render(state)))
                    if reader and name == "inventory":
                        from .paired_decision import hud

                        pixels = hud(rgb)
                        query = np.concatenate(
                            [
                                pixels.ravel(),
                                [0],
                                count_features(pixels, templates).ravel(),
                            ]
                        ).astype(np.float32)
                        distances = ((bank - query) ** 2).sum(1)
                        stage = int(votes[distances == distances.min()].sum(0).argmax())
                    else:
                        stage = (
                            select(inventory, rgb)
                            if name == "inventory"
                            else int(
                                (features(rgb, prev, templates) @ weights).argmax()
                            )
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
    suffix = ("-reader" if reader else "") + ("-noop" if matched_previous else "")
    (ROOT / "metrics" / f"scene-pairs{suffix}.json").write_text(json.dumps(results))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--reader", action="store_true")
    parser.add_argument("--matched-previous", action="store_true")
    args = parser.parse_args()
    main(args.reader, args.matched_previous)
