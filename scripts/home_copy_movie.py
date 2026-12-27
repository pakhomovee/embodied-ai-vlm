"""Pair recorded frames with autonomous PhysX propagation of saved controls."""

import argparse
import json
import subprocess

import cv2 as cv
import numpy as np

from .align_iphone import ffmpeg
from .home_copy_replay import OUT, TAKES, add_profiles, profile, read, replay


def movie(
    label, samples=4, *, physical=False, refined=False, photometric=False, pilot=False
):
    folder, *_ = read(label)
    rows = [
        json.loads(line) for line in (folder / "frames.jsonl").read_text().splitlines()
    ]
    names = ("phone", "wrist")
    times = {v: np.array([r["t"] for r in rows if r["camera"] == v]) for v in names}
    videos = {v: cv.VideoCapture(str(folder / f"{v}.mp4")) for v in names}
    OUT.mkdir(exist_ok=True, parents=True)
    prefix, config = profile(physical, refined, photometric, pilot)
    # Frame stamps are arrival times. When available, compensate the wrist
    # stream by its measured lag. Neither stream affects propagation.
    times["wrist"] -= config.get("wrist_lag_s", 0)
    previous = {}
    path = OUT / f"{prefix}-{label}.mp4"
    proc = subprocess.Popen(
        [
            ffmpeg(),
            "-loglevel",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "bgr24",
            "-video_size",
            "1280x1008",
            "-framerate",
            "12",
            "-i",
            "pipe:0",
            "-an",
            "-threads",
            "3",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "veryfast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ],
        stdin=subprocess.PIPE,
    )

    def sample(sim, t):
        if sim.tick % (sim.hz // 12):
            return
        header = np.full((48, 1280, 3), (36, 30, 22), np.uint8)
        for x, text in [
            (18, f"RECORDED    /    {label}      {t:05.2f} s"),
            (658, "SIMULATED    /    sent commands"),
        ]:
            cv.putText(
                header,
                text,
                (x, 32),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (245, 242, 235),
                1,
                cv.LINE_AA,
            )
        panes = [header]
        for view in names:
            cap = videos[view]
            index = int(np.argmin(abs(times[view] - t)))
            # A slow stream can map adjacent samples to the same frame.
            if view not in previous or previous[view][0] != index:
                while cap.get(cv.CAP_PROP_POS_FRAMES) < index:
                    if not cap.grab():
                        raise OSError(view)
                ok, raw = cap.read()
                if not ok:
                    raise OSError(view)
                previous[view] = (index, raw)
            _, raw = previous[view]
            synthetic = sim.render(view, samples)[:, :, ::-1]
            if view == "phone":
                raw, synthetic = (
                    cv.resize(im[:, 60:1020], (640, 480), interpolation=cv.INTER_AREA)
                    for im in (raw, synthetic)
                )
            panes.append(np.hstack((raw, synthetic)))
        proc.stdin.write(np.vstack(panes).tobytes())

    try:
        result = replay(label, config, sample=sample)
    finally:
        for cap in videos.values():
            cap.release()
        proc.stdin.close()
        proc.wait()
    if proc.returncode:
        raise RuntimeError("Could not encode replay")
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("take", choices=list(TAKES))
    parser.add_argument("--samples", type=int, default=4)
    add_profiles(parser)
    args = parser.parse_args()
    movie(
        args.take,
        args.samples,
        physical=args.physical,
        refined=args.refined,
        photometric=args.photometric,
        pilot=args.pilot,
    )
