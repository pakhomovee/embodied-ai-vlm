"""Freeze labeled decision points before evaluating planner tokens."""

import json

import jax
import numpy as np
from craftax.craftax_classic.renderer import make_craftax_pixel_renderer
from craftax.craftax_env import make_craftax_env_from_name
from PIL import Image

from .bc import ROOT, serialization
from .decision_audit import OUT, controller, digest, save, scores, top
from .paired_decision import with_wood
from .scene_pairs import features, scenes, train
from .tasks import FLAGS, STAGES, Action, decide, image_of


def acceptable(env, state, key):
    """Also accept a move that reaches the teacher's stage milestone just as soon."""
    stage, teacher = decide(state, 0)
    if stage not in (0, 1) or teacher not in (
        Action.LEFT,
        Action.RIGHT,
        Action.UP,
        Action.DOWN,
    ):
        return [teacher.value]

    def duration(first, limit):
        s, rng = state, key
        for t in range(1, limit + 1):
            rng, sk = jax.random.split(rng)
            a = first if t == 1 else decide(s, 0)[1]
            _, s, _, done, _ = env.step(sk, s, a.value, env.default_params)
            if (stage == 0 and s.inventory.wood > state.inventory.wood) or (
                stage == 1 and s.achievements[FLAGS[1].value]
            ):
                return t
            if done:
                break
        return None

    limit = duration(teacher, 16)
    result = [teacher.value]
    if limit:
        for move in (Action.LEFT, Action.RIGHT, Action.UP, Action.DOWN, Action.DO):
            if move != teacher and duration(move, limit) is not None:
                result.append(move.value)
    return result


def cases(out, seeds, historical=False):
    out.mkdir(exist_ok=True, parents=True)
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    render = jax.jit(env.get_obs)
    high = jax.jit(make_craftax_pixel_renderer(16))
    model = controller()
    labels = json.loads((ROOT / "metrics/perception-inputs/labels.json").read_text())
    if historical:
        weights = train(None)
        np.save(out / "scene-ridge.npy", weights)
        old = json.loads((ROOT / "metrics/scene-pairs.json").read_text())
        hashes = {r["turns"][0]["rgb_sha256"] for r in old}
    rows = []
    swaps = []
    for seed in seeds:
        key, rk = jax.random.split(jax.random.key(seed))
        _, reset = env.reset(rk, env.default_params)

        def add(group, state, prev, rng, seed=seed):
            stage, teacher = decide(state, 0)
            img = image_of(render(state))
            file = f"{seed}-{group}.png"
            img.save(out / file)
            allowed = acceptable(env, state, rng)
            base = scores(model, img, prev)
            rows.append(
                {
                    "group": group,
                    "seed": seed,
                    "tick": int(state.timestep),
                    "wood": int(state.inventory.wood),
                    "rgb": file,
                    "rgb_sha256": digest(img.tobytes()),
                    "previous": prev,
                    "stage": stage,
                    "stage_text": STAGES[stage],
                    "teacher": teacher.value,
                    "acceptable": allowed,
                    "cnn_top3": top(base),
                    "cnn_correct": int(base.argmax()) in allowed,
                }
            )
            return img

        for wood in (0, 3):
            state = with_wood(reset, wood)
            img = add(f"reset{wood}", state, 0, key)
            assert decide(state, 0)[0] == int(wood == 3)
            image_of(high(state) / 255).save(out / f"{seed}-reset{wood}-16px.png")
            for label in labels:
                if (
                    label["probe"] == "wood"
                    and label["seed"] == seed
                    and int(label["answer"]) == wood
                ):
                    np.testing.assert_array_equal(
                        img,
                        Image.open(ROOT / "metrics/perception-inputs" / label["file"]),
                    )
        for (state, prev), group in zip(scenes(env, reset, key), ["before", "post"]):
            img = add(group, state, prev, key)
            if historical:
                assert digest(img.tobytes()) in hashes
            if group == "post":
                (out / f"{seed}-post.msgpack").write_bytes(
                    serialization.to_bytes(
                        jax.tree.map(
                            lambda v: (
                                jax.random.key_data(v)
                                if hasattr(v, "dtype")
                                and jax.dtypes.issubdtype(v.dtype, jax.dtypes.prng_key)
                                else v
                            ),
                            state,
                        )
                    )
                )
                if historical:
                    rgb = np.asarray(img)
                    swaps.append(
                        {
                            "seed": seed,
                            "rgb_sha256": digest(rgb.tobytes()),
                            "place": (features(rgb, prev) @ weights)[0].tolist(),
                            "noop": (features(rgb, 0) @ weights)[0].tolist(),
                        }
                    )
                _, later, _, done, _ = env.step(
                    jax.random.fold_in(key, 1), state, 0, env.default_params
                )
                assert not done and decide(later, 0)[1] == Action.MAKE_WOOD_PICKAXE
                _, check, _, _, _ = env.step(
                    jax.random.fold_in(key, 2),
                    later,
                    Action.MAKE_WOOD_PICKAXE.value,
                    env.default_params,
                )
                assert check.achievements[FLAGS[2].value]
                add("post-noop", later, 0, key)
        state, prev, rng = reset, 0, key
        for _ in range(4):
            prev = int(scores(model, image_of(render(state)), prev).argmax())
            rng, sk = jax.random.split(rng)
            _, state, _, done, _ = env.step(sk, state, prev, env.default_params)
            if done or state.achievements[FLAGS[2].value]:
                break
        else:
            add("ordinary-cnn-tick4", state, prev, rng)
    save(out / "cases.json", rows)
    if historical:
        save(out / "swap.json", swaps)


if __name__ == "__main__":
    cases(OUT / "dev", range(3000, 3020), True)
