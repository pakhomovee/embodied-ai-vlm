"""Reconstruct privileged labels after play, auditing frames against recorded hashes."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .tasks import Action, decide, image_of
from craftax.craftax_env import make_craftax_env_from_name
import jax
import numpy as np


def audit(path, out):
    runs = json.loads(path.read_text())
    env = make_craftax_env_from_name("Craftax-Classic-Pixels-v1", auto_reset=False)
    render = jax.jit(env.get_obs)
    agreements = Counter()
    scenes = []
    for r in runs:
        task = r["task"]
        key, rk = jax.random.split(jax.random.key(r["seed"]))
        obs, s = env.reset(rk, env.default_params)
        if r["paired"]:
            s = s.replace(inventory=s.inventory.replace(wood=np.int32(3)))
            obs = render(s)
        for name in r["teacher_lead_in"]:
            key, sk = jax.random.split(key)
            obs, s, _, _, _ = env.step(sk, s, Action[name].value, env.default_params)
        mismatched = []
        for v in r["turns"]:
            if v["op"] != "A":
                continue
            i = v["frame"]
            rgb = np.asarray(image_of(obs))
            verified = hashlib.sha256(rgb.tobytes()).hexdigest() == v["frame_sha256"]
            if not verified:
                mismatched.append(i)
            stage, label = decide(s, task)
            if i % 4 == 0 and v.get("subgoal") is not None:
                if verified:
                    agreements["matched_decisions"] += 1
                    agreements["correct_decisions"] += int(v["subgoal"] == stage)
                if i == 0:
                    scenes.append(
                        dict(
                            seed=r["seed"],
                            task=task,
                            paired=r["paired"],
                            selected=v["subgoal"],
                            reference=stage,
                            frame_verified=verified,
                        )
                    )
            key, sk = jax.random.split(key)
            obs, s, _, _, _ = env.step(
                sk, s, Action[v["action"]].value, env.default_params
            )
        agreements["episodes"] += 1
        agreements["episodes_all_frames_equal"] += int(not mismatched)
        agreements["frame_mismatches"] += len(mismatched)
    out.write_text(json.dumps(dict(counts=agreements, initial=scenes), indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("episodes", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    audit(args.episodes, args.out)
