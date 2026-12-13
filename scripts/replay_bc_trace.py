"""Isolate model numerical drift, simulator command replay and RGB drift on recorded traces."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from omegaconf import OmegaConf

from so101.policy.actor import InferencePolicy, load_actor
from so101.policy.observation import VIEWS
from so101.trainer.runtime import runtime_info, write_json


def replay_trace(directory, policy, physics=False):
    meta = json.loads((directory / "episode.json").read_text())
    if meta["task"] != policy.task or meta["source"] != "policy":
        raise ValueError(f"{directory}: wrong policy trace")
    execution = meta["execution"]
    policy.configure(execution["execute"], execution["temporal_ensemble"], execution["ensemble_coefficient"])
    result = dict(seed=meta["reset"]["seed"], steps=0, first_difference={}, max_abs={})
    env = None

    def compare(key, predicted, recorded, t, tolerance=0.):
        error = float(np.max(np.abs(np.asarray(predicted, float) - np.asarray(recorded, float))))
        result["max_abs"][key] = max(error, result["max_abs"].get(key, 0.))
        if error > tolerance:
            result["first_difference"].setdefault(key, t)

    try:
        if physics:
            from so101.simulator.lift_env import LiftEnv
            from so101.simulator.stack_env import StackEnv
            env = (LiftEnv if policy.task == "lift" else StackEnv)(OmegaConf.create(meta["config"]))
            live, _ = env.reset(seed=result["seed"])
        for t, line in enumerate((directory / "steps.jsonl").read_text().splitlines()):
            row = json.loads(line)
            obs = {"prompt": meta["prompt"], "state": row["state"], "images": {}}
            for role in VIEWS:
                bgr = cv2.imread(str(directory / role / f"{t:06}.png"))
                obs["images"][role] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            # Teacher-force last issued commands as well as images and measured joints.
            action = policy.get_actions(obs)
            compare("issued", action, row["applied_action"], t, 1.e-5)
            if policy.chunk is not None:
                compare("chunk_normalized", policy.chunk, row["chunk_normalized"], t, 1.e-6)
            policy.history.previous_target = np.asarray(row["applied_action"], np.float32)
            if env is not None:
                if env.done:
                    result["first_difference"]["early_terminal"] = t
                    break
                for role in VIEWS:
                    compare(role, live["images"][role], obs["images"][role], t)
                compare("state", live["state"]["right_arm"], row["state"]["right_arm"], t, 1.e-4)
                live, _, _, _, info = env.step(row["applied_action"])
                for key in ("cube_pose", "bottom_height_m", "center_offset_m", "grasped", "released"):
                    if key in row:
                        compare(key, info[key], row[key], t, 1.e-5)
                for role, xyz in row.get("object_centers_m", {}).items():
                    compare(role, info["object_centers_m"][role], xyz, t, 1.e-5)
                if info["reason"] != row["reason"] or info["contact_jaws"] != row["contact_jaws"]:
                    result["first_difference"].setdefault("event", t)
            result["steps"] += 1
        if result["steps"] != meta["steps"] and "early_terminal" not in result["first_difference"]:
            raise ValueError(f"Incomplete trace {directory}")
        return result
    finally:
        if env is not None:
            env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--physics", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    actor, ckpt = load_actor(args.checkpoint, args.device)
    policy = InferencePolicy(actor, ckpt["task"], ckpt["model"], ckpt["targets"], args.device)
    results = [replay_trace(directory, policy, args.physics) for directory in args.traces]
    write_json(args.output, dict(runtime=runtime_info(args.device), physics=args.physics, episodes=results))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
