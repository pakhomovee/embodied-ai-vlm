"""Measure full-frame and local sensor discrepancies at fixed replay ticks."""

import argparse
import csv
import subprocess
import sys

import cv2
import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.verify_ta_cameras import recording, sample_times, target

OUT = replay.ROOT / "runs/sensor-render"


def edges(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    return cv2.magnitude(
        *(cv2.Sobel(gray, cv2.CV_32F, i, 1 - i, ksize=3, scale=0.25) for i in [0, 1])
    )


def score(a, b, green):
    # Split the frame at every possible column. Retain the worst decile
    # to expose localized defects that disappear in the full-image average.
    diff = cv2.absdiff(a, b).mean(axis=-1)
    p, q = [target(x, green, False) for x in (a, b)]
    return {
        "mae": diff.mean(),
        "column90": np.percentile(diff.mean(axis=0), 90),
        "edge_mae": np.abs(edges(a) - edges(b)).mean(),
        "bias": float(b.mean() - a.mean()),
        "error": np.linalg.norm(np.subtract(p[:2], q[:2])),
    }


def sample(profile, task, ep, mode, dest):
    env = replay.replay_env(task, ep, profile)
    env.station.cameras.high_fidelity = mode != "original"
    try:
        path, requests = replay.initialize(env, replay.cases(profile)[task, ep])
        data = replay.archive(task)
        times = sample_times(
            np.stack(data["observation.state"][data["episode_index"] == ep])
        )
        views = (
            ["front", "right_wrist", "left_wrist"]
            if task == "sort"
            else ["front", "wrist"]
        )
        real = {v: recording(task, ep, v, times, len(path)) for v in views}
        steps = replay.replay_frames(env, path, requests, stop_at_terminal=False)
        images = []
        for t in range(max(times) + 1):
            if t:
                next(steps)
            if t not in times:
                continue
            sim = env.world.images(dual_arm=task == "sort")
            for view in views:
                a, b = real[view][t], sim[view][:, :, ::-1]
                if mode == "fit":
                    images.append(
                        np.stack(
                            [
                                cv2.resize(x, (160, 120), interpolation=cv2.INTER_AREA)
                                for x in (a, b)
                            ]
                        )
                    )
                yield dict(
                    task=task,
                    episode=ep,
                    frame=t,
                    view=view,
                    **score(a, b, view == "left_wrist"),
                )
        if images:
            np.savez_compressed(
                dest / f"{task}-{ep}.npz",
                frames=np.array(images).reshape(len(times), len(views), 2, 120, 160, 3),
            )
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["fit", "original", "current"])
    parser.add_argument("--setup", default="station_8490", choices=replay.WALKTHROUGHS)
    parser.add_argument("--task", choices=replay.ENVS)
    parser.add_argument("--batch", type=int)
    args = parser.parse_args()
    dest = OUT / args.setup / args.mode
    dest.mkdir(parents=True, exist_ok=True)
    if args.batch is None:
        for task in [args.task] if args.task else ("sort", "lift", "stack"):
            with (dest / f"{task}.csv").open("w") as stream:
                count = sum(k[0] == task for k in replay.cases(args.setup))
                for start in range(0, count, 25):
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "scripts.verify_sensor_render",
                            args.mode,
                            "--setup",
                            args.setup,
                            "--task",
                            task,
                            "--batch",
                            str(start),
                        ],
                        check=True,
                    )
                    part = dest / f"{task}-{start}.csv"
                    with part.open() as chunk:
                        if start:
                            next(chunk)
                        stream.writelines(chunk)
        return
    with (dest / f"{args.task}-{args.batch}.csv").open("w", newline="") as stream:
        writer = None
        for task, ep in replay.cases(args.setup):
            if (
                task != args.task
                or not args.batch <= ep < args.batch + 25
                or (ep % 10 != 0 if args.mode == "fit" else ep % 5 != 3)
            ):
                continue
            for row in sample(args.setup, task, ep, args.mode, dest):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
            print(task, ep, flush=True)


if __name__ == "__main__":
    main()
