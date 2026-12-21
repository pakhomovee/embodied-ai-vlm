"""Offline diagnostic replay for the two Sort sessions. No hardware commands."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import sapien

from scripts import replay_ta_fixed as replay
from scripts.inspect_wrist_pickup import boundary
from scripts.policy_camera_samples import set_pose
from scripts.verify_ta_cameras import recording, target
from so101.simulator.wrist import OPTICAL

OUT = replay.ROOT / "runs/diagnostic"
PROFILE = "station_8490"


def schedule(ep, length):
    times = {}
    with (replay.ROOT / "experiments/records/ta-jaw-events.csv").open() as f:
        for r in csv.DictReader(f):
            if r["task"] != "sort" or int(r["episode"]) != ep or not r["jaw_start"]:
                continue
            for dt in (-24, -18, -12, -8, 2, 8):
                t = int(r["jaw_start"]) + dt
                if 0 <= t < length:
                    times[t] = r["side"], dt
    return times


def camera(world, side):
    return {"left": world.left_wrist, "right": world.wrist, "front": world.front}[side]


def optical_pose(cam):
    pose = cam.global_pose.to_transformation_matrix().astype(float)
    return pose[:3, 3], pose[:3, :3] @ OPTICAL


def adjust(env, fit, ep):
    from so101.config import compose_run

    session = "sort_A" if ep < 49 else "sort_B"
    ref = compose_run(
        "sort_env",
        [
            f"setup={PROFILE}",
            f"setup.front_view={session}",
            "top_alignment@setup=archive",
        ],
    ).setup.cameras
    for side in ("front", "left", "right"):
        cam = camera(env.world, side)
        delta = np.array(fit[session if side == "front" else side])
        change = np.eye(4)
        change[:3, 3] = OPTICAL @ delta[:3] * 0.001
        change[:3, :3] = OPTICAL @ cv2.Rodrigues(np.deg2rad(delta[3:6]))[0] @ OPTICAL.T
        if side == "front":
            base = sapien.Pose(
                [
                    ref.front_from_near_m,
                    0.6 - ref.front_from_left_m,
                    ref.front_height_m,
                ],
                ref.front_orientation_wxyz,
            )
            cam.entity.pose = base * sapien.Pose(change)
        else:
            cam.local_pose = cam.local_pose * sapien.Pose(change)
            f = cam.get_intrinsic_matrix()[0, 0] * (1 + delta[6])
            cam.set_perspective_parameters(cam.near, cam.far, f, f, 320, 240, 0)


def track(env, t, ep):
    # Optional external reconstruction file. Quaternions are wxyz and pose
    # refers to the collision center, not the mesh origin on its bottom face.
    poses = json.loads((OUT / "poses" / f"{ep}.json").read_text())[str(t)]
    for name, cube in env.cubes.items():
        pose = np.array(poses[name], float)
        if (
            pose.shape != (7,)
            or not np.isfinite(pose).all()
            or abs(np.linalg.norm(pose[3:]) - 1) > 1e-4
        ):
            raise ValueError(f"Invalid {name} pose at frame {t}")
        cube.body.entity.pose = (
            sapien.Pose(pose[:3], pose[3:]) * cube.shape.local_pose.inv()
        )


def collect(ep, mode, fit):
    env = replay.replay_env("sort", ep, PROFILE)
    try:
        path, requests = replay.initialize(env, replay.cases(PROFILE)["sort", ep])
        times = schedule(ep, len(path))
        if not times:
            return []
        views = ["front", "left_wrist", "right_wrist"]
        video = {v: recording("sort", ep, v, times, len(path)) for v in views}
        if fit and mode == "static":
            first = recording("sort", ep, "front", [0], len(path))[0]
            prev = env.world.images(dual_arm=True)["front"][:, :, ::-1]
            adjust(env, fit, ep)
            new = env.world.images(dual_arm=True)["front"][:, :, ::-1]
            errors = []
            for color in (False, True):
                centers = np.array(
                    [target(im, color, True)[:2] for im in (first, prev, new)]
                )
                errors.append(np.linalg.norm(centers[1:] - centers[0], axis=1).tolist())
            (OUT / "static/after" / f"{ep}-reset.json").write_text(json.dumps(errors))
        elif fit:
            adjust(env, fit, ep)
        steps = replay.replay_frames(env, path, requests, stop_at_terminal=False)
        snapshots = {}
        if mode == "measured":
            for t in range(max(times) + 1):
                if t:
                    next(steps)
                if t in times:
                    snapshots[t] = {k: v.body.entity.pose for k, v in env.cubes.items()}
        rows = []
        for t in range(max(times) + 1):
            if mode == "physics" and t:
                next(steps)
            if t not in times:
                continue
            side, dt = times[t]
            green = side == "left"
            view = side + "_wrist"
            cube = env.cubes["green" if green else "red"]
            if mode == "measured":
                for name, pose in snapshots[t].items():
                    env.cubes[name].body.entity.pose = pose
            if mode != "physics":
                set_pose(env, path[t])
            if mode == "tracked":
                track(env, t, ep)
            sim = env.world.images(dual_arm=True)
            cam = camera(env.world, side)
            p, R = optical_pose(cam)
            z = ((cube.pose.p - p) @ R)[2]
            row = {"ep": ep, "t": t, "side": side, "dt": dt, "z": float(z)}
            for v in ("front", view):
                a, b = video[v][t], sim[v][:, :, ::-1]
                prefix = "top" if v == "front" else "wrist"
                for label, im in [("real", a), ("sim", b)]:
                    row[prefix + "_" + label] = [
                        float(x) if np.isfinite(x) else None
                        for x in target(im, green, v == "front")
                    ]
                    if v != "front":
                        row[label + "_edge"] = boundary(im, green)
                row[prefix + "_mae"] = float(cv2.absdiff(a, b).mean())
                if ep in (43, 68):
                    folder = OUT / mode / ("after" if fit else "before")
                    folder.mkdir(exist_ok=True, parents=True)
                    cv2.imwrite(
                        str(folder / f"{ep}-{t}-{prefix}.png"), np.hstack([a, b])
                    )
            rows.append(row)
        return rows
    finally:
        env.close()


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["static", "physics", "tracked", "measured"])
    ap.add_argument("--fit", type=Path)
    ap.add_argument("--episodes", type=int, nargs="+", default=list(range(3, 100, 5)))
    ap.add_argument("--batch", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not args.batch:
        for i in range(0, len(args.episodes), 8):
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "scripts.diagnostic_replay",
                    args.mode,
                    "--batch",
                    "--episodes",
                    *map(str, args.episodes[i : i + 8]),
                    *(["--fit", str(args.fit)] if args.fit else []),
                ],
                check=True,
            )
        return
    fit = json.loads(args.fit.read_text()) if args.fit else None
    folder = OUT / args.mode / ("after" if fit else "before")
    folder.mkdir(exist_ok=True, parents=True)
    for ep in args.episodes:
        rows = collect(ep, args.mode, fit)
        (folder / f"{ep}.json").write_text(
            json.dumps(rows, default=float, allow_nan=False)
        )
        print(ep, len(rows), flush=True)


if __name__ == "__main__":
    run()
