"""Compare original and calibrated cameras on replayed TA motor targets.

Run from the checkout using python -m scripts.compare_ta_rgb --split dev.
Requires the local TA LeRobot v3 archive, duckdb and SAPIEN. No policy is loaded.
"""

import argparse
import csv
import hashlib
from pathlib import Path

import cv2
import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.benchmark_motor_tracking import STATION, episodes
from scripts.replay_motor_response import recording, start_scene
from scripts.ta_rgb_metrics import metrics
from scripts.verify_ta_cameras import recording as video
from scripts.verify_ta_cameras import sample_times
from so101.actuator.ta import demo_degrees
from so101.simulator.aligned import PROFILE
from so101.simulator.motor_driver import SimDriver
from so101.simulator.motor_physics import prepare_station


def roster(part):
    if part in ("fit", "dev"):
        for task in ("lift", "stack", "sort"):
            group = sorted(ep for t, ep in episodes("train") if t == task)
            for index, ep in enumerate(group):
                if (index % 5 == 2) == (part == "dev"):
                    yield task, ep
    else:
        yield from episodes(part)


def replay_rgb(task, ep, commands, q, times, profile):
    """Set the initial pose once. Subsequent states are physical responses."""
    env = replay.replay_env(task, ep, STATION, wrist_fit=True)
    try:
        prepare_station(env)
        env.station.cameras.visual_profile = profile
        env.config.max_steps = len(q) - 1
        start_scene(env, replay.cases(STATION)[task, ep], q[0])
        driver = SimDriver(env, profile="physical")
        # Keep the complete track even if the task succeeded early.
        measure = env.measure_tick
        env.measure_tick = lambda: (measure()[0], None)
        states = []
        images = {}
        for t in range(len(q)):
            actual = q[0]
            if t:
                obs, *_ = driver.step(commands[t - 1])
                actual = np.concatenate(list(obs["state"].values()))
            cube_poses = [np.r_[c.pose.p, c.pose.q] for c in env.cubes.values()]
            states.append(np.concatenate([actual, *cube_poses]))
            if t in times:
                images[t] = env.world.images(dual_arm=task == "sort")
        return hashlib.sha256(np.asarray(states).tobytes()).hexdigest(), images
    finally:
        env.close()


def compare(task, ep):
    data, ids = recording(task, ep)
    # Use the same dataset-to-degrees conversion as the benchmark.
    env = replay.replay_env(task, ep, STATION, wrist_fit=True)
    try:
        prepare_station(env)
        q = demo_degrees(np.stack(data["observation.state"][ids]), env.station.arm)
        commands = demo_degrees(np.stack(data["action"][ids]), env.station.arm)
    finally:
        env.close()
    times = sample_times(q)
    original, before = replay_rgb(task, ep, commands, q, times, None)
    calibrated, after = replay_rgb(task, ep, commands, q, times, PROFILE)
    if original != calibrated:
        raise RuntimeError(f"Changed trajectory for {task} {ep}")
    for view in before[times[0]]:
        real = video(task, ep, view, times, len(q))
        for phase, t in enumerate(times):
            image = cv2.cvtColor(real[t], cv2.COLOR_BGR2RGB)
            for profile, render in (("original", before), (PROFILE, after)):
                yield dict(
                    task=task,
                    episode=ep,
                    phase=phase,
                    t=t,
                    view=view,
                    n=len(q),
                    profile=profile,
                    trajectory=original,
                    **metrics(image, render[t][view], view, task),
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["fit", "dev", "val", "test"], default="dev")
    parser.add_argument("--output", type=Path, default=Path("runs/ta-rgb.csv"))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    args = parser.parse_args()
    if not 0 <= args.shard < args.count:
        parser.error("Require 0 <= shard < count")
    cv2.setNumThreads(1)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    writer = None
    with args.output.open("x", newline="") as f:
        for index, (task, ep) in enumerate(roster(args.split)):
            if index % args.count != args.shard:
                continue
            for row in compare(task, ep):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
            f.flush()
            print(task, ep, "matched", flush=True)


if __name__ == "__main__":
    main()
