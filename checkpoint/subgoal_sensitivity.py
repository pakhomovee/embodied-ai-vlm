"""Same-frame counterfactuals on completed-planner trajectories. Never feeds labels into live play."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name
from .tasks import Action, decide, image_of
from .bc import initial, serialization, ROOT


def audit(runs, destination):
    trained = initial("expert", 7)
    trained = serialization.from_bytes(
        trained, (ROOT / "jobs/expert/state.msgpack").read_bytes()
    )

    @jax.jit
    def choices(rgb, prev, task):
        logits, _ = trained.apply_fn(
            trained.params,
            jnp.broadcast_to(rgb, (6, *rgb.shape)),
            jnp.full(6, prev),
            jnp.full(6, task),
            jnp.arange(6),
            jnp.zeros((6, 128)),
        )
        return logits.argmax(-1)

    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    render = jax.jit(env.get_obs)
    counts = Counter()
    by_stage = [Counter() for _ in range(6)]
    for e in runs:
        task = e["task"]
        key, rk = jax.random.split(jax.random.key(e["seed"]))
        obs, s = env.reset(rk, env.default_params)
        if e["paired"]:
            s = s.replace(inventory=s.inventory.replace(wood=np.int32(3)))
            obs = render(s)
        prev = held = 0
        for v in e["turns"]:
            assert v["op"] == "A"
            rgb = np.asarray(image_of(obs))
            assert hashlib.sha256(rgb.tobytes()).hexdigest() == v["frame_sha256"]
            stage, label = decide(s, task)
            if v["frame"] % 4 == 0:
                held = stage
            predicted = np.asarray(choices(rgb, prev, task))
            action = Action[v["action"]].value
            oracle = int(predicted[held])
            fact = dict(
                frames=1,
                action_reproduced=int(predicted[v["subgoal"]] == action),
                all_six_agree=int(np.all(predicted == predicted[0])),
                wrong_instruction=int(v["subgoal"] != held),
                oracle_changes_action=int(oracle != action),
                planner_action_matches_teacher=int(action == label.value),
                oracle_action_matches_teacher=int(oracle == label.value),
            )
            counts.update(fact)
            by_stage[stage].update(fact)
            prev = action
            key, sk = jax.random.split(key)
            obs, s, _, _, _ = env.step(sk, s, action, env.default_params)
    destination.write_text(json.dumps(dict(counts=counts, by_stage=by_stage), indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    audit(json.loads(args.runs.read_text()), args.destination)
