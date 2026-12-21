"""Decode matched original sample times for synchronized visual inspection."""

from concurrent.futures import ThreadPoolExecutor

import cv2

from scripts.demo_frame_reuse import jobs
from scripts.geometry_samples import events

from .masks import OUT

FRAMES = OUT / "frames"


def times(t, e, n):
    steps = {0, n - 1}
    ev = events()
    for s in ("left", "right"):
        if (t, e, s) not in ev:
            continue
        start = ev[t, e, s][0]
        if t == "sort" and s == "left":
            steps.update(range(start - 60, start + 85, 4))
        steps.update(
            start + dt
            for dt in [
                -32,
                -24,
                -18,
                -12,
                -8,
                -4,
                0,
                4,
                8,
                12,
                16,
                20,
                24,
                28,
                32,
                36,
                40,
                44,
                52,
                60,
                72,
            ]
        )
    return sorted(i for i in steps if 0 <= i < n)


def path(t, e, i, v):
    return FRAMES / f"{t}-{e}-{i}-{v}.jpg"


def extract(job):
    t, v, file, segments = job
    cap = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    for e, lo, hi in segments:
        selected = set(times(t, e, hi - lo))
        for i in range(hi - lo):
            if not cap.grab():
                raise RuntimeError(file)
            if i in selected and not path(t, e, i, v).exists():
                ok, im = cap.retrieve()
                assert ok and cv2.imwrite(
                    str(path(t, e, i, v)), im, [cv2.IMWRITE_JPEG_QUALITY, 94]
                )
    cap.release()


if __name__ == "__main__":
    FRAMES.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(
            pool.map(
                extract, [item for t in ("sort", "stack", "lift") for item in jobs(t)]
            )
        )
