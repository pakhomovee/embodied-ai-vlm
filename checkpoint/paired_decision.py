"""Matched instruction rollouts and a supervised six-choice reset baseline."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name

from .bc import ROOT, initial, serialization, shards
from .collect import SPLITS
from .tasks import FLAGS, Action, decide, image_of


def with_wood(state, n):
    return state.replace(inventory=state.inventory.replace(wood=np.int32(n)))


def hud(rgb):
    # The two inventory rows occupy the bottom 14 pixels of a native frame.
    return rgb[..., -14:, :, :].reshape(-1, 14 * 63 * 3).astype(np.float32) / 255


def fit_planner():
    # Nearest training HUD among the six teacher stages for the wooden goal.
    # Include all stages from the stone task too; encode the goal as a feature.
    features, labels = [], []
    for shard in shards("train"):
        features.append(np.column_stack([hud(shard["rgb"]), shard["task"] * 10]))
        labels.extend(shard["label_stage"])
    unique, inverse = np.unique(
        np.concatenate(features).astype(np.float32), axis=0, return_inverse=True
    )
    votes = np.zeros((len(unique), 6), dtype=int)
    np.add.at(votes, (inverse, labels), 1)
    return unique, votes


def select(planner, frame):
    features, votes = planner
    x = np.append(hud(frame), np.float32(0))  # Wooden-pickaxe goal.
    distances = np.sum((features - x) ** 2, axis=1)
    return int(votes[distances == distances.min()].sum(axis=0).argmax())


def run(name="expert", confirmation=False):
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    render = jax.jit(env.get_obs)
    expert = serialization.from_bytes(
        initial("gated-expert" if name == "gated-expert" else "expert", 7),
        (ROOT / "jobs" / name / "state.msgpack").read_bytes(),
    )

    @jax.jit
    def act(rgb, previous, instruction):
        logits, _ = expert.apply_fn(
            expert.params,
            rgb[None],
            jnp.array([previous]),
            jnp.array([0]),
            jnp.array([instruction]),
            jnp.zeros((1, 128)),
        )
        return logits.argmax()

    def rollout(scene, key, instruction, teacher):
        state, rng, prev = scene, key, Action.NOOP.value
        actions = []
        for _ in range(16):
            if teacher:
                _, a = decide(with_wood(state, 0) if instruction == 0 else state, 0)
                action = a.value
            else:
                action = int(
                    act(np.asarray(image_of(render(state))), prev, instruction)
                )
            rng, sk = jax.random.split(rng)
            _, state, _, done, _ = env.step(sk, state, action, env.default_params)
            actions.append(Action(action).name)
            flags = np.asarray(state.achievements)
            for i in (0, 1):
                if flags[FLAGS[i].value]:
                    return {"first": i, "actions": actions}
            if done:
                break
            prev = action
        return {"first": None, "actions": actions}

    planner = fit_planner()
    rows = []
    for seed in range(5000, 5020) if confirmation else SPLITS["dev"]:
        key, rk = jax.random.split(jax.random.key(seed))
        _, original = env.reset(rk, env.default_params)
        scene = with_wood(original, 3)
        paired = []
        for wood in (0, 3):
            frame = np.asarray(image_of(render(with_wood(original, wood))))
            paired.append(select(planner, frame))

        teachers = [rollout(scene, key, i, True) for i in (0, 1)]
        eligible = all(r["first"] == i for i, r in enumerate(teachers))
        rows.append(
            {
                "seed": seed,
                "planner": paired,
                "eligible": eligible,
                "teachers": teachers,
                "expert": [rollout(scene, key, i, False) for i in (0, 1)]
                if eligible
                else [],
            }
        )
    filename = "paired-decisions" if name == "expert" else f"paired-decisions-{name}"
    if confirmation:
        filename += "-confirmation"
    (ROOT / "metrics" / (filename + ".json")).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--expert",
        choices=("expert", "paired-expert", "gated-expert"),
        default="expert",
    )
    parser.add_argument("--confirmation", action="store_true")
    args = parser.parse_args()
    run(args.expert, args.confirmation)
