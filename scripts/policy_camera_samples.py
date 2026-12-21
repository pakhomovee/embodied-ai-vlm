"""Static cube and measured joint replay for pre-contact camera calibration."""

import argparse
import subprocess
import sys

import cv2
import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.report_walkthroughs import rows
from scripts.verify_ta_cameras import recording, target

OUT = replay.ROOT / "runs/policy-cameras"
OFFSETS = (-24, -18, -12, -8, -4, -2, 2)


def set_pose(env, joint_path):
    for drive, pose in zip(env.drives.values(), joint_path, strict=True):
        q = drive.arm.qpos.copy()
        q[drive.indices] = pose
        drive.arm.set_qpos(q)


def extract(profile, start):
    OUT.mkdir(exist_ok=True, parents=True)
    cases = replay.cases(profile)
    events = rows(replay.ROOT / "experiments/records/ta-jaw-events.csv")
    for ep in range(start, min(100, start + 20)):
        dest = OUT / f"{profile}-{ep:03d}.npz"
        if dest.exists():
            continue
        env = replay.replay_env("sort", ep, profile)
        try:
            path, _ = replay.initialize(env, cases["sort", ep])
            bundle = {}
            for side in ("left", "right"):
                event = next(
                    r
                    for r in events
                    if r["task"] == "sort"
                    and int(r["episode"]) == ep
                    and r["side"] == side
                )
                if not event["jaw_start"]:
                    continue
                start = int(event["jaw_start"])
                frames = [start + dt for dt in OFFSETS if 0 <= start + dt < len(path)]
                view = side + "_wrist"
                real = recording("sort", ep, view, frames, len(path))
                for t in frames:
                    set_pose(env, path[t])
                    sim = env.world.images(dual_arm=True)[view][:, :, ::-1]
                    for label, im in [("sim", sim), ("real", real[t])]:
                        key = f"{side}_{t - start}_{label}"
                        bundle[key] = np.asarray(target(im, side == "left", False))
                        bundle[key + "_small"] = cv2.resize(
                            im, (160, 120), interpolation=cv2.INTER_AREA
                        )
            np.savez_compressed(dest, **bundle)
            print(ep, flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", choices=replay.WALKTHROUGHS, default="station_8490")
    parser.add_argument("--offset", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.offset is None:
        for start in range(0, 100, 20):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.policy_camera_samples",
                    "--setup",
                    args.setup,
                    "--offset",
                    str(start),
                ],
                check=True,
            )
    else:
        extract(args.setup, args.offset)
