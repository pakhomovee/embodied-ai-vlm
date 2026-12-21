"""Re-render excluded episodes at measured poses and with independent contact replay."""

import argparse
import json
import subprocess
import sys

import cv2
import numpy as np

from scripts.geometry_fit import PROFILE, replay
from scripts.geometry_samples import OUT, events, frame
from scripts.policy_camera_samples import set_pose
from scripts.verify_ta_cameras import target

EXAMPLES = {("lift", 8), ("stack", 13), ("sort", 43), ("sort", 68), ("sort", 3)}


def measure(task, ep, fit, profile):
    env = replay.replay_env(task, ep, profile, geometry=fit)
    folder = OUT / profile / ("after" if fit else "before")
    folder.mkdir(exist_ok=True, parents=True)
    try:
        path, requests = replay.initialize(env, replay.cases(profile)[task, ep])
        schedule = []
        for (name, i, side), (start, color) in events().items():
            if task == name and ep == i:
                for dt in (-24, -18, -12, -8, 2, 8):
                    if 0 <= start + dt < len(path):
                        schedule.append((start + dt, side, color, dt))
        rows = []

        def sample(t, side, color, dt, mode):
            images = env.world.images(dual_arm=task == "sort")
            for v in (
                ["front"]
                if mode == "reset"
                else ["front", side + "_wrist" if task == "sort" else "wrist"]
            ):
                real = cv2.imread(str(frame(task, ep, v, t)))
                sim = images[v][:, :, ::-1]
                err = cv2.absdiff(real, sim).mean()
                xy = np.array(
                    [
                        target(im, color == "green", v == "front")[:2]
                        for im in [real, sim]
                    ]
                )
                distance = (
                    float(np.linalg.norm(xy[0] - xy[1]))
                    if np.isfinite(xy).all()
                    else None
                )
                rows.append(
                    {
                        "task": task,
                        "episode": ep,
                        "t": t,
                        "side": side,
                        "dt": dt,
                        "mode": mode,
                        "view": v,
                        "mae": err,
                        "center": distance,
                    }
                )
                if (task, ep) in EXAMPLES:
                    cv2.imwrite(str(folder / f"{task}-{ep}-{t}-{mode}-{v}.png"), sim)

        sample(0, "right", "red", None, "reset")
        if task != "lift":
            sample(0, "left", "green", None, "reset")
        steps = replay.replay_frames(env, path, requests, stop_at_terminal=False)
        prev = 0
        for t, side, color, dt in sorted(schedule):
            for _ in range(prev, t):
                next(steps)
            prev = t
            sample(t, side, color, dt, "physics")
        # Restore the starting cube positions independently of contact replay.
        for color, cube in env.cubes.items():
            import sapien

            r = replay.cases(profile)[task, ep]
            x, y, a = [float(r[color + "_" + k]) for k in ("x_m", "y_m", "yaw_rad")]
            cube.body.entity.pose = sapien.Pose(
                [x, y, 0], [np.cos(a / 2), 0, 0, np.sin(a / 2)]
            )
        for t, side, color, dt in schedule:
            if dt < 0:
                set_pose(env, path[t])
                sample(t, side, color, dt, "static")
        (folder / f"{task}-{ep}.json").write_text(json.dumps(rows, allow_nan=False))
        print(task, ep, fit, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", default=PROFILE)
    ap.add_argument("--examples", action="store_true")
    ap.add_argument("--batch", nargs="+")
    args = ap.parse_args()
    if args.batch:
        for key in args.batch:
            t, e, f = key.split(":")
            measure(t, int(e), bool(int(f)), args.profile)
    else:
        samples = sorted(
            (t, i)
            for t, i in replay.cases(PROFILE)
            if i % 5 == 3 and (not args.examples or (t, i) in EXAMPLES)
        )
        todo = [
            f"{t}:{i}:{f}"
            for t, i in sorted(samples, key=lambda k: k not in EXAMPLES)
            for f in (0, 1)
        ]
        for j in range(0, len(todo), 6):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.validate_arm_geometry",
                    "--profile",
                    args.profile,
                    "--batch",
                    *todo[j : j + 6],
                ],
                check=True,
            )
