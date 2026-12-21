"""Render a metric scan or replay as an orbit, optionally export synchronized real/sim overlays."""

import argparse
import subprocess
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.verify_ta_cameras import recording
from scripts.view_ta import Camera, render
from so101.simulator.walkthrough import scanned_scene, set_walkthrough_pose


@contextmanager
def encode(path, size, fps):
    with TemporaryDirectory(dir=path.parent) as folder:
        staged = Path(folder) / path.name
        command = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{size[0]}x{size[1]}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-threads",
            "2",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(staged),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                yield lambda frame: encoder.stdin.write(
                    np.ascontiguousarray(frame).tobytes()
                )
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"Unable to encode {path}")
        staged.replace(path)


def orbit(station, out, *, scan):
    out.parent.mkdir(parents=True, exist_ok=True)
    env = replay.replay_env("sort", None, station, lighting="walkthrough")
    try:
        env.capture_images = False
        env.reset(seed=3)
        scene = env.world.scene
        camera = Camera(env.config.operator_view, overview=True)
        if scan:
            scene = scanned_scene(station)
        else:
            set_walkthrough_pose(env, station)
        eye = scene.add_camera("Orbit", 1920, 1280, np.deg2rad(49), 0.005, 5)
        camera.distance = 1.17
        camera.target = np.array([0.18, 0.27, 0.15])
        camera.elevation = np.deg2rad(32)
        with encode(out, (960, 640), 24) as write:
            for i in range(120):
                camera.yaw = np.deg2rad(-125 + 3 * i)
                bgr = render(env.world, eye, camera.pose(), "free", scene)[:, :, ::-1]
                write(bgr)
                if i == 0:
                    cv2.imwrite(str(out.with_suffix(".jpg")), bgr)
    finally:
        env.close()


def paired(station, task, episode, out, *, refit=False):
    out.parent.mkdir(parents=True, exist_ok=True)
    env = replay.replay_env(task, episode, station)
    try:
        row = replay.cases(station, green_fit=refit)[task, episode]
        path, requests = replay.initialize(env, row)
        ticks = replay.replay_frames(env, path, requests, stop_at_terminal=False)
        views = (
            ["front", "left_wrist", "right_wrist"]
            if task == "sort"
            else ["front", "wrist"]
        )
        times = set(range(0, len(path), 2))
        real = {v: recording(task, episode, v, times, len(path)) for v in views}
        size = (360 * 3, 270 * len(views) + 32)
        with encode(out, size, 15) as write:
            for i in range(len(path)):
                if i:
                    next(ticks)
                if i not in times:
                    continue
                sim = env.world.images(dual_arm=task == "sort")
                rows = []
                for view in views:
                    a = cv2.resize(real[view][i], (360, 270))
                    b = cv2.resize(sim[view][:, :, ::-1], (360, 270))
                    rows.append(np.hstack((a, b, cv2.addWeighted(a, 0.5, b, 0.5, 0))))
                title = np.zeros((32, size[0], 3), np.uint8)
                for x, label in [
                    (5, f"TA {task} {episode}   {i / 30:.2f} s"),
                    (365, station + (" / refitted start" if refit else "")),
                    (725, "Overlay 50%"),
                ]:
                    cv2.putText(
                        title, label, (x, 23), 0, 0.62, (240, 240, 240), 1, cv2.LINE_AA
                    )
                write(np.vstack((title, *rows)))
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station", choices=replay.WALKTHROUGHS)
    parser.add_argument("--view", choices=["scan", "sim", "paired"], default="scan")
    parser.add_argument("--task", choices=replay.ENVS, default="sort")
    parser.add_argument("--episode", type=int, default=23)
    parser.add_argument(
        "--refit-green",
        action="store_true",
        help="Compare the image-derived Sort placement sensitivity",
    )
    args = parser.parse_args()
    if args.refit_green and (args.task != "sort" or args.view != "paired"):
        parser.error("--refit-green requires --view paired --task sort")
    base = replay.ROOT / "runs/walkthroughs" / args.station
    if args.view == "paired":
        paired(
            args.station,
            args.task,
            args.episode,
            base
            / f"{args.task}-{args.episode}{'-refit' if args.refit_green else ''}.mp4",
            refit=args.refit_green,
        )
    else:
        orbit(args.station, base / f"{args.view}-orbit.mp4", scan=args.view == "scan")
