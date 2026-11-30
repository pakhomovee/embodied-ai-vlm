"""Build wooden-pickaxe supervision from train demonstrations and native placement forks."""

import json

import jax
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name

from .bc import ROOT, sequences
from .decision_audit import controller, digest, scores
from .decision_cases import cases
from .paired_decision import with_wood
from .scene_pairs import scenes
from .tasks import FLAGS, decide, image_of
from .wood_inputs import read_count

PRIMARY = "TTTATTTATA"
TRAIN = range(2000, 2016)
CONFIRM = range(7200, 7208)
DATA = ROOT / "metrics/schedule-adaptation"
SHORT = ("collect wood", "place table", "craft tool")
STEPS = ("collect wood", "place table", "craft wooden pickaxe")


def build():
    DATA.mkdir(exist_ok=True)
    templates = np.load(ROOT / "metrics/wood-templates.npy").astype(np.float32)
    cnn = controller()
    frames, labels, bases = [], [], []

    def add(seed, group, t, rgb, prev, stage, action):
        from PIL import Image

        frame = Image.fromarray(np.asarray(rgb))
        count = read_count(frame, templates)
        assert 0 <= stage <= 2
        frames.append(np.asarray(frame))
        bases.append(scores(cnn, frame, prev))
        labels.append(
            {
                "seed": seed,
                "group": group,
                "tick": t,
                "count": count,
                "previous": int(prev),
                "stage": int(stage),
                "action": int(action),
                "budget": (3, 3, 1)[t % 3],
            }
        )

    for ep in sequences("train"):
        seed = int(ep["seed"][0])
        if seed not in TRAIN or ep["task"][0] or ep["paired"][0]:
            continue
        for t, rgb in enumerate(ep["rgb"]):
            add(
                seed,
                "ordinary",
                t,
                rgb,
                ep["previous"][t],
                ep["label_stage"][t],
                ep["action"][t],
            )
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    render = jax.jit(env.get_obs)
    for seed in TRAIN:
        key, rk = jax.random.split(jax.random.key(seed))
        _, reset = env.reset(rk, env.default_params)
        before, post = scenes(env, reset, key)
        _, later, _, done, _ = env.step(
            jax.random.fold_in(key, 1), post[0], 0, env.default_params
        )
        assert not done
        for group, (state, prev) in (
            ("supplied", (with_wood(reset, 3), 0)),
            ("before", before),
            ("post", post),
            ("post-noop", (later, 0)),
        ):
            rng = key
            for t in range(32):
                stage, action = decide(state, 0)
                add(seed, group, t, image_of(render(state)), prev, stage, action.value)
                rng, sk = jax.random.split(rng)
                _, state, _, done, _ = env.step(
                    sk, state, action.value, env.default_params
                )
                prev = action.value
                if done or state.achievements[FLAGS[2].value]:
                    break
    for i, row in enumerate(labels):
        if row["tick"]:
            prior = labels[i - 1]
            assert (row["seed"], row["group"], row["tick"], row["previous"]) == (
                prior["seed"],
                prior["group"],
                prior["tick"] + 1,
                prior["action"],
            )
    np.savez_compressed(
        DATA / "train.npz", frames=np.stack(frames), base=np.stack(bases)
    )
    (DATA / "segments.json").write_text(json.dumps(labels))
    cases(DATA / "confirmation", CONFIRM)
    print("train segments", len(labels), "confirmation maps", len(CONFIRM))


def cnn_rollouts():
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    cnn = controller()
    rows = []
    for seed in range(CONFIRM.start, CONFIRM.start + 4):
        rng, rk = jax.random.split(jax.random.key(seed))
        _, reset = env.reset(rk, env.default_params)
        for wood in (0, 3):
            state, key, previous = with_wood(reset, wood), rng, 0
            image = image_of(env.get_obs(state))
            events = []
            for tick in range(32):
                action = int(scores(cnn, image, previous).argmax())
                key, sk = jax.random.split(key)
                obs, state, _, done, _ = env.step(sk, state, action, env.default_params)
                after = image_of(obs)
                events.append(
                    {
                        "tick": tick,
                        "rgb": digest(image.tobytes()),
                        "previous": previous,
                        "action": action,
                        "after": digest(after.tobytes()),
                    }
                )
                success = bool(state.achievements[FLAGS[2].value])
                if success or done:
                    break
                previous, image = action, after
            rows.append(
                {"seed": seed, "wood": wood, "success": success, "events": events}
            )
    (DATA / "cnn-episodes.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cnn-only", action="store_true")
    if parser.parse_args().cnn_only:
        cnn_rollouts()
    else:
        build()
