"""CPU hosted comparison. Each provider gets the same ten frames and one live map."""

import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
from .tasks import Action, FLAGS, image_of
from pilot import API, api_move, provider_session
from .bc import sequences
import jax
from PIL import Image
from craftax.craftax_env import make_craftax_env_from_name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("provider", choices=API)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    _, key_name, model = API[args.provider]
    if args.provider == "openai" and not os.getenv(key_name):
        raise SystemExit(f"{key_name} unavailable")
    goal = "Make a wooden pickaxe."
    actions = list(Action)
    with provider_session(args.provider, "Craftax crafting matched frames and live episode", 22) as session, args.out.open("x") as fp:

        def call(im, prev, **metadata):
            start = time.monotonic()
            action, status, reply_ms, served, _ = api_move(
                session, args.provider, model, im, prev, goal=goal, actions=actions
            )
            row = dict(
                **metadata,
                status=status,
                request_through_parse_ms=1000 * (time.monotonic() - start),
                response_ms=reply_ms,
                requested=model,
                served=served,
                image_size=[189, 189],
                previous=prev.name,
                action=action.name if action else None,
                goal=goal,
                vocabulary=[a.name for a in actions],
                simulator_paused=True,
            )
            return action, row

        def record(row):
            fp.write(json.dumps(row) + "\n")
            fp.flush()

        for e in sequences("dev"):
            if int(e["seed"][0]) >= 3005:
                break
            if e["task"][0] or e["paired"][0]:
                continue
            i = int(e["seed"][0]) - 3000
            for t in [i % 3, len(e["tick"]) - 1 - (i % 2)]:
                _, row = call(
                    Image.fromarray(e["rgb"][t]),
                    Action(e["previous"][t]),
                    mode="matched",
                    seed=int(e["seed"][t]),
                    tick=t,
                    stage=int(e["label_stage"][t]),
                )
                record(row)
                if row["status"] not in ("ok", "invalid_action"):
                    return
        env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
        key, reset = jax.random.split(jax.random.key(3000))
        obs, s = env.reset(reset, env.default_params)
        prev = Action.NOOP
        for t in range(12):
            action, row = call(image_of(obs), prev, mode="live", seed=3000, tick=t)
            if action is None:
                record(row)
                break
            key, sk = jax.random.split(key)
            obs, s, _, done, _ = env.step(sk, s, action.value, env.default_params)
            row["flags"] = np.asarray(s.achievements)[[f.value for f in FLAGS]].tolist()
            record(row)
            if bool(done) or row["flags"][2]:
                break
            prev = action


if __name__ == "__main__":
    main()
