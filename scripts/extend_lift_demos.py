"""Replay existing Lift targets and record physically successful hold tails."""
import argparse
from itertools import chain, repeat
import json
from pathlib import Path
import shutil

from omegaconf import OmegaConf

from so101.config import compose_run
from so101.actuator.targets import JointTargets
from so101.data.recording import EpisodeRecorder, sampled_poses
from so101.simulator.lift_env import LiftEnv


def extend(episode, root, hold):
    meta = json.loads((episode / "episode.json").read_text())
    with (episode / "steps.jsonl").open() as stream:
        actions = [json.loads(line)["applied_action"] for line in stream]
    original = OmegaConf.create(meta["config"])
    for key in ("hold_s", "hold_drift_m", "hold_linear_m_s", "hold_angular_rad_s", "hold_motion_filter_s",
                "max_steps"):
        original[key] = hold[key]
    env = LiftEnv(original)
    recorder = None
    try:
        obs, reset = env.reset(seed=meta["reset"]["seed"])
        targets = JointTargets(**compose_run("training").targets)
        targets.validate_drive(env.drives["right"])
        previous = obs["state"]["right_arm"]
        if sampled_poses(reset["spawn"]) != sampled_poses(meta["reset"]["spawn"]):
            raise ValueError(f"Reset differs from {episode.name}")
        recorder = EpisodeRecorder(root, env, "hold_replay", reset)
        recorder.meta["parent_episode"] = episode.name
        for requested in chain(actions, repeat(actions[-1])):
            action = targets.demonstration(requested, previous)
            following, reward, terminated, truncated, info = env.step(action)
            info["requested_action"] = requested
            previous = info["applied_action"]
            recorder.transition(obs, reward, terminated, truncated, info)
            obs = following
            if terminated or truncated:
                if terminated and info["reason"] == "success":
                    return str(recorder.finish(obs, "success"))
                return info["reason"]
    finally:
        if recorder is not None:
            recorder.close()
            if recorder.directory.exists():
                shutil.rmtree(recorder.directory)
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/sim/lift"))
    parser.add_argument("--episode", action="append", default=[], help="Select specific source IDs")
    args = parser.parse_args()
    hold = compose_run("lift_hold_env")
    existing = {}
    for path in sorted(args.data.glob("lift-*/episode.json")):
        if not path.parent.name.endswith(".partial"):
            existing[path.parent.name] = json.loads(path.read_text())
    if missing := set(args.episode) - existing.keys():
        parser.error(f"Unknown episode IDs: {sorted(missing)}")
    completed = {meta.get("parent_episode") for meta in existing.values() if meta["outcome"] == "success"}
    for name in args.episode or existing:
        meta = existing[name]
        if (name not in completed and meta["task"] == "lift" and meta["outcome"] == "success"
                and not meta["config"].get("hold_s") and meta["source"] != "reference"):
            print(f"{name} -> {extend(args.data / name, args.data, hold)}", flush=True)


if __name__ == "__main__":
    main()
