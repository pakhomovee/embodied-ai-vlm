"""Score the camera-driven Home Wall controller on random walls, optionally with a disturbance half-way."""
import argparse
import json
import time
from pathlib import Path

import cv2 as cv
import numpy as np

from so101.policy.scripted.home_copy import home_kinematics
from so101.policy.scripted.home_wall import HomeWallPolicy
from so101.simulator.home_copy_task import ARMS, HZ
from so101.simulator.home_wall_task import DISTURBANCES, HomeWallTask

JOINT_DEG, CAMERA_MM = 0.5, 2.0


def episode(seed, columns=None, *, arm="refined", disturb="none", calibration_error=False, video=None, heights=None, target=None,
            trace=None):
    task = HomeWallTask(seed, columns, arm=arm, disturb=disturb, heights=heights, target=target)
    kin = home_kinematics(task.sim)
    rng = np.random.default_rng([seed, 1])
    if calibration_error:
        kin.offset_deg = kin.offset_deg + rng.uniform(-JOINT_DEG, JOINT_DEG, 5)
    policy = HomeWallPolicy(kin, trace, wrist_mount=task.sim.wrist_mount)
    if calibration_error:
        policy.phone.pose[:2, 3] += rng.uniform(-CAMERA_MM, CAMERA_MM, 2)
    writer = None
    if video:
        Path(video).parent.mkdir(parents=True, exist_ok=True)
        writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"mp4v"), HZ, (1280, 850))
    observation, info, longest, idle, error = task.observe(), task.score(), 0.0, 0, None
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
    return dict(seed=seed, arm=arm, disturb=disturb, disturbed=task.disturbed, calibration_error=calibration_error,
                success=task.reason == "success", reason=task.reason or ("error" if error else "controller stopped"),
                error=error, steps=task.steps, target=task.target,
                read=None if policy.report is None else policy.report["columns"], stack=info["stack"],
                cubes=sum(map(len, task.target)), cubes_correct=info["cubes_correct"], complete=info["complete"],
                gap_mm=info["gap_mm"], step_mm=info["step_mm"], turn_deg=info["turn_deg"], fixes=policy.fixes,
                longest_think_s=round(longest, 2), log=policy.log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--columns", type=int, choices=range(1, 5), help="number of piles (default: random, 2 to 4)")
    parser.add_argument("--heights", type=lambda t: [int(h) for h in t.split("-")], help="pile heights, such as 2-4-1")
    parser.add_argument("--build", type=Path, help="JSON file with the exact wall, such as configs/home_copy_build.json")
    parser.add_argument("--arm", choices=ARMS, default="refined")
    parser.add_argument("--disturb", choices=DISTURBANCES, default="none",
                        help="once half-way: shift a standing cube (nudge) or throw it off the wall (knock)")
    parser.add_argument("--calibration-error", action="store_true")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", type=Path, help="film the first episode at 3x speed")
    args = parser.parse_args()
    target = json.loads(args.build.read_text())["columns"] if args.build else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a") as out:
        for i, seed in enumerate(range(args.seed_start, args.seed_start + args.seeds)):
            row = episode(seed, args.columns, arm=args.arm, disturb=args.disturb, calibration_error=args.calibration_error,
                          heights=args.heights, target=target,
                          video=args.video if not i else None)
            print(json.dumps(row), file=out, flush=True)
            print(seed, "-".join(str(len(p)) for p in row["target"]), args.disturb, row["reason"], row["steps"], flush=True)


if __name__ == "__main__":
    main()
