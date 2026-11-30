"""Equal-budget schedules with a complete game-trained subgoal choice per T."""

import json

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name

from .bc import ROOT, initial, serialization
from .collect import SPLITS
from .paired_decision import fit_planner, select, with_wood
from .tasks import FLAGS, Action, image_of


def main(name="paired-expert", repeat_control=False):
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    render = jax.jit(env.get_obs)
    expert = serialization.from_bytes(
        initial("gated-expert" if name == "gated-expert" else "expert", 7),
        (ROOT / "jobs" / name / "state.msgpack").read_bytes(),
    )
    planner = fit_planner()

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
    for seed in SPLITS["dev"]:
        key, rk = jax.random.split(jax.random.key(seed))
        _, reset = env.reset(rk, env.default_params)
        for wood in (0, 3):
            for schedule in ("TAA", "TTAA") if repeat_control else ("TATA", "TTAA"):
                state, rng, prev = with_wood(reset, wood), key, 0
                frame = np.asarray(image_of(render(state)))
                trace = []
                first_success = None
                for op in schedule * 16:
                    if op == "T":
                        stage = select(planner, frame)
                        trace.append([op, stage])
                    else:
                        prev = int(act(frame, prev, stage))
                        rng, sk = jax.random.split(rng)
                        obs, state, _, done, _ = env.step(
                            sk, state, prev, env.default_params
                        )
                        frame = np.asarray(image_of(obs))
                        trace.append([op, Action(prev).name])
                        if state.achievements[FLAGS[2].value] and first_success is None:
                            first_success = sum(entry[0] == "A" for entry in trace)
                        if done:
                            break
                results.append(
                    {
                        "seed": seed,
                        "wood": wood,
                        "schedule": schedule,
                        "first_success": first_success,
                        "trace": trace,
                    }
                )
    (
        ROOT
        / "metrics"
        / f"paired-schedules-{name}{'-repeat' if repeat_control else ''}.json"
    ).write_text(json.dumps(results))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--expert", choices=("paired-expert", "gated-expert"), default="paired-expert"
    )
    parser.add_argument("--repeat-control", action="store_true")
    args = parser.parse_args()
    main(args.expert, args.repeat_control)
