"""Score the camera-driven Home Copy controller on random scenes, one JSON line per episode.

    python -m scripts.evaluate_home_copy --levels 4 --seeds 10 --output output/home-copy/4.jsonl

``--calibration-error`` gives the controller a slightly wrong station: each joint zero is off by up to
0.5 degrees and the phone camera by up to 2 mm sideways, drawn once per episode.
"""
import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from so101.policy.scripted.home_copy import HomeCopyPolicy, home_kinematics
from so101.simulator.home_copy_task import ARMS, HZ, HomeCopyTask

JOINT_DEG, CAMERA_MM = 0.5, 2.0


def episode(seed, levels, *, arm="refined", calibration_error=False, video=None, visuals=True):
    task = HomeCopyTask(seed, levels, arm=arm, visuals=visuals)
    kin = home_kinematics(task.sim)
    if calibration_error:
        rng = np.random.default_rng([seed, 1])
        kin.offset_deg = kin.offset_deg + rng.uniform(-JOINT_DEG, JOINT_DEG, 5)
    policy = HomeCopyPolicy(kin, wrist_mount=task.sim.wrist_mount)
    if calibration_error:
        policy.phone.pose[:2, 3] += rng.uniform(-CAMERA_MM, CAMERA_MM, 2)
    writer = None
    if video:
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"mp4v"), 30, (1280, 850))
    observation, longest, idle, error, info = task.observe(), 0.0, 0, None, task.score()
    while task.reason is None:
        began = time.monotonic()
        try:
            action = policy.act(observation)
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            break
        longest = max(longest, time.monotonic() - began)
        observation, info = task.step(action)
        if writer and task.steps % 3 == 0:
            writer.write(cv.cvtColor(task.sim.render("overview"), cv.COLOR_RGB2BGR))
        idle = idle + 1 if policy.done else 0
        if idle > 2 * HZ:
            break
    if writer:
        writer.release()
    return dict(seed=seed, levels=levels, arm=arm, calibration_error=calibration_error, success=task.reason == "success",
                reason=task.reason or ("error" if error else "controller stopped"), error=error, steps=task.steps,
                target=task.target, read=policy.report, stack=info["stack"], levels_correct=info["levels_correct"],
                longest_think_s=round(longest, 2), log=policy.log[-40:])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--levels", type=int, default=4, choices=range(1, 7))
    parser.add_argument("--arm", choices=ARMS, default="refined", help="simulated arm calibration")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path, help="film the first episode at 3x speed")
    parser.add_argument("--calibration-error", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a") as out:
        for i, seed in enumerate(range(args.seed_start, args.seed_start + args.seeds)):
            row = episode(seed, args.levels, arm=args.arm, calibration_error=args.calibration_error,
                          video=args.video if i == 0 else None)
            print(json.dumps(row), file=out, flush=True)
            print(seed, args.levels, args.arm, row["reason"], row["steps"], flush=True)


if __name__ == "__main__":
    main()
