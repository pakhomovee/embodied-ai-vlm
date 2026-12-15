"""Collect paired pre-command RGB/joints and post-adapter expert commands."""

import argparse
import hashlib
import json
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
from omegaconf import OmegaConf

from so101.actuator.targets import JointTargets
from so101.config import compose_run
from so101.evaluation.rollouts import make_env
from so101.expert.lift import LiftExpert
from so101.policy.observation import resize_views

root = Path("data")


def init():
    global env, targets
    cv2.setNumThreads(1)
    env = make_env("lift")
    env.capture_images = True
    targets = JointTargets(**compose_run("training").targets)
    assert env.required_ticks == 720 and env.config.max_steps == 45 * env.config.control_hz


def collect(index):
    path = root / f"{index:04}.npz"
    if path.exists():
        with np.load(path) as data:
            row = json.loads(str(data["row"]))
            if row["version"] != LiftExpert.version:
                raise ValueError(f"Different expert in {path}. Use a new run directory.")
            return row
    for retry in range(8):
        seed = 1200000 + index + retry * 10000
        obs, _ = env.reset(seed=seed)
        targets.validate_drive(env.drives["right"])
        expert = LiftExpert(targets)
        prev = obs["state"]["right_arm"].copy()
        states, frames, actions, phases = [], [], [], []
        while not env.done:
            frames.append(resize_views(obs["images"], (192, 144)))
            states.append(obs["state"]["right_arm"].copy())
            cmd = expert.act(env, prev)
            phases.append(expert.phase)
            obs, _, _, _, info = env.step(cmd)
            prev = np.array(info["applied_action"], dtype=np.float32)
            if not np.array_equal(cmd, prev):
                raise ValueError("drive changed command")
            actions.append(prev)
        if info["reason"] == "success":
            break
        print("rejected", seed, info["reason"], flush=True)
    else:
        raise RuntimeError(index)
    rgb = np.stack(frames)
    assert rgb.shape == (len(actions), 2, 3, 144, 192) and rgb.dtype == np.uint8
    assert np.min(rgb[0].std(axis=(1, 2, 3))) > 2
    rgb[1:] = rgb[1:] - rgb[:-1]
    encoded = zlib.compress(rgb.tobytes(), 1)
    row = {
        "index": index,
        "seed": seed,
        "steps": len(actions),
        "split": "train" if index < 1000 else "validation",
        "version": expert.version,
        "reason": info["reason"],
        "bytes": len(encoded),
        "hash": hashlib.sha256(encoded).hexdigest(),
    }
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as f:
        np.savez(
            f,
            row=json.dumps(row),
            states=states,
            actions=actions,
            phases=phases,
            delta=np.frombuffer(encoded, dtype=np.uint8),
        )
    temp.replace(path)
    return row


if __name__ == "__main__":
    start = time.time()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--episodes", type=int, default=1100)
    args = parser.parse_args()
    n, workers = args.episodes, args.workers
    if not 1 <= n <= 1100 or workers < 1:
        parser.error("Use 1–1100 episodes and at least one worker")
    root.mkdir(exist_ok=True)
    environment = OmegaConf.to_container(compose_run("lift_hold_env"), resolve=True)
    config = root / "environment.json"
    if config.exists() and json.loads(config.read_text()) != environment:
        parser.error("Existing demonstrations use a different environment. Use a new run directory.")
    config.write_text(json.dumps(environment, indent=2))
    rows = []
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn"), initializer=init) as pool:
        for row in pool.map(collect, range(n)):
            rows.append(row)
            if len(rows) <= 5 or len(rows) % 10 == 0:
                print(len(rows), "/", n, "elapsed_s", round(time.time() - start, 1), row, flush=True)
    assert len({r["seed"] for r in rows}) == n
    (root / f"manifest-{n}.json").write_text(json.dumps(rows, indent=2))
    print("DONE", n, flush=True)
