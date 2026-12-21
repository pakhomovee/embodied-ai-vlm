"""Decode native demo frames at fixed offsets; no simulation or fitting."""

import csv
from concurrent.futures import ThreadPoolExecutor

import cv2

from scripts.demo_frame_reuse import ROOT, jobs

OUT = ROOT / "runs/geometry"
OFFSETS = (-30, -24, -18, -14, -12, -10, -8, -4, 2, 8, 22)


def events():
    with (ROOT / "experiments/records/ta-jaw-events.csv").open() as f:
        return {
            (r["task"], int(r["episode"]), r["side"]): (
                int(r["jaw_start"]),
                r["object_color"],
            )
            for r in csv.DictReader(f)
            if r["jaw_start"]
        }


def frame(task, ep, view, t):
    return OUT / "samples" / f"{task}-{ep}-{view}-{t}.png"


def extract(job):
    task, view, path, segments = job
    ev = events()
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != 30:
        raise RuntimeError(path)
    try:
        for ep, lo, hi in segments:
            times = {0}
            for side in ("left", "right"):
                if (task, ep, side) in ev and (
                    view == "front" or view.startswith(side) or view == "wrist"
                ):
                    times.update(ev[task, ep, side][0] + d for d in OFFSETS)
            assert cap.get(cv2.CAP_PROP_POS_FRAMES) == lo
            for t in range(hi - lo):
                if not cap.grab():
                    raise RuntimeError(path)
                if t in times:
                    ok, im = cap.retrieve()
                    if not ok or not cv2.imwrite(
                        str(frame(task, ep, view, t)),
                        im,
                        [cv2.IMWRITE_PNG_COMPRESSION, 1],
                    ):
                        raise RuntimeError((task, ep, t))
    finally:
        cap.release()
    print(path, flush=True)


if __name__ == "__main__":
    (OUT / "samples").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(extract, [j for t in ("sort", "lift", "stack") for j in jobs(t)]))
