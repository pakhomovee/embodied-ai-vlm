"""Run the scripted Lift or Stack expert: measure its success rate and optionally record demos.

The expert reads simulator object poses, which the course allows for data collection
and scoring but not for the deployable policy. Recorded episodes use the same
directory format as the operator recorder (source "scripted"), so the LeRobot exporter
and BC loader accept them.

    # success rate on the held-out test seeds, without rendering (fast)
    uv run --locked python scripts/run_scripted.py --task lift --episodes 100 --no-images
    # record 200 demos away from the validation (300000+) and test (500000+) seeds
    uv run --locked python scripts/run_scripted.py --task stack --episodes 200 \
        --seed-start 100000 --record-dir dataset/sim/stack-scripted
"""
import argparse
import json
import shutil
import time
from math import sqrt
from pathlib import Path

from so101.config import compose_run
from so101.data.recording import EpisodeRecorder
from so101.policy.scripted.expert import EXPERTS
from so101.policy.scripted.world import CameraWorld

ENVIRONMENTS = {"lift": "lift_hold_env", "stack": "stack_env", "sort": "sort_env"}


def wilson(successes, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def make_env(task, overrides):
    config = compose_run(ENVIRONMENTS[task], overrides)
    if task == "lift":
        from so101.simulator.lift_env import LiftEnv
        return LiftEnv(config)
    if task == "stack":
        from so101.simulator.stack_env import StackEnv
        return StackEnv(config)
    from so101.simulator.sort_env import SortEnv
    return SortEnv(config)


class LazyImages(dict):
    """Camera frames rendered only when the policy asks for them, once per step.

    Without --record-dir the camera policy reads the front frame a handful of times per
    episode, so rendering every view at every step would only cost time.
    """

    def __init__(self, env):
        super().__init__()
        self.env = env

    def __missing__(self, role):
        self.update(self.env.world.images(dual_arm=len(self.env.arms) == 2))
        return dict.__getitem__(self, role)


def observe(env, obs):
    if not env.capture_images and not obs["images"]:
        obs = {**obs, "images": LazyImages(env)}
    return obs


def run_episode(env, task, seed, record_dir, perception="sim"):
    obs, reset = env.reset(seed=seed)
    expert = EXPERTS[task]()
    expert.reset(env if perception == "sim" else CameraWorld(env.config, roles=env.roles))
    writer = EpisodeRecorder(record_dir, env, f"scripted_{perception}" if perception != "sim" else "scripted",
                             reset) if record_dir else None
    info = {"reason": None}
    try:
        while True:
            following, reward, terminated, truncated, info = env.step(expert.act(observe(env, obs)))
            if writer:
                writer.transition(obs, reward, terminated, truncated, info)
            obs = following
            if terminated or truncated:
                break
        path = None
        if writer:
            writer.meta["expert_log"] = expert.log
            path = writer.finish(obs, info["reason"])
    finally:
        if writer:
            writer.close()
    return {"seed": seed, "outcome": info["reason"], "steps": info["step"], "log": expert.log,
            "path": str(path) if path else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", choices=sorted(EXPERTS), required=True)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed-start", type=int,
                        help="first seed; default 500000 (test seeds) or 100000 when recording")
    parser.add_argument("--record-dir", help="save every episode in the operator-recorder format")
    parser.add_argument("--keep-failures", action="store_true", help="keep recorded failed episodes")
    parser.add_argument("--perception", choices=("sim", "camera"), default="sim",
                        help="sim: read cube poses from the simulator (collection). camera: only the "
                             "front camera, joint state and station calibration (deployable)")
    parser.add_argument("--no-images", action="store_true",
                        help="render no frames the policy does not ask for (not with --record-dir)")
    parser.add_argument("--env-override", action="append", default=[],
                        help="Hydra override, e.g. reset_profile=augmented")
    parser.add_argument("--output", help="write a JSON report")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if args.no_images and args.record_dir:
        parser.error("Recording needs camera images; drop --no-images")
    start = args.seed_start if args.seed_start is not None else (100_000 if args.record_dir else 500_000)

    env = make_env(args.task, args.env_override)
    env.capture_images = not args.no_images
    results = []
    began = time.time()
    try:
        for seed in range(start, start + args.episodes):
            result = run_episode(env, args.task, seed, args.record_dir, args.perception)
            if result["path"] and result["outcome"] != "success" and not args.keep_failures:
                shutil.rmtree(result["path"])
                result["path"] = None
            results.append(result)
            print(f"seed {seed}: {result['outcome']} in {result['steps']} steps  {'; '.join(result['log'])}",
                  flush=True)
    finally:
        env.close()

    successes = sum(r["outcome"] == "success" for r in results)
    low, high = wilson(successes, len(results))
    summary = {"task": args.task, "episodes": len(results), "successes": successes,
               "success_rate": successes / len(results), "wilson95": [low, high],
               "seed_start": start, "mean_success_steps": (
                   sum(r["steps"] for r in results if r["outcome"] == "success") / successes if successes else None),
               "perception": args.perception, "env_overrides": args.env_override, "seconds": round(time.time() - began, 1)}
    print(json.dumps(summary, indent=2))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({**summary, "episodes_detail": results}, indent=2))


if __name__ == "__main__":
    main()
