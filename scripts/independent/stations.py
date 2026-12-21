"""Look for station changes without using simulated wrist projections."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from scripts.demo_frame_reuse import jobs
from scripts.phase4.extract import read

from .extract import OUT

DEST = OUT / "stations"
DEST.mkdir(exist_ok=True, parents=True)


def appearance(job):
    t, view, path, segments = job
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    for e, lo, hi in segments:
        flags = read(t, e, view)
        total = np.zeros((4, 240, 400), np.float32)
        for i in range(hi - lo):
            assert cap.grab()
            if flags[i][0] or i % 4:
                continue
            ok, im = cap.retrieve()
            assert ok
            # Mostly tabletop, away from the fingers and frame border.
            y = cv2.cvtColor(im[60:300, 120:520], cv2.COLOR_BGR2GRAY).astype("f")
            use = (y > 110) & (y < 244) & (abs(y - cv2.blur(y, (15, 15))) < 6)
            use = cv2.erode(use.astype("uint8"), np.ones((11, 11), "uint8"))
            total[0] += use
            total[1] += (y - cv2.GaussianBlur(y, (9, 9), 1.6)) * use
            total[2] += (cv2.blur(y, (7, 7)) - cv2.blur(y, (41, 41))) * use
            total[3] += (y - y[use > 0].mean()) * use if use.any() else 0
        np.save(DEST / f"{view}-{e}.npy", total)
    cap.release()


if __name__ == "__main__":
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(appearance, jobs("sort")))
