"""Fresh chromatic contours from raw frames. No rendered images or simulation state."""

import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from scripts.demo_frame_reuse import ROOT, jobs
from scripts.phase4.extract import read

OUT = ROOT / "runs/occlusion"
CACHE = OUT / "masks"


def contour(ch, green, front):
    b, g, r = ch
    lead, other = (g, r) if green else (r, g)
    d = cv2.subtract(lead, cv2.max(b, other))
    # Keep strongly chromatic dark regions. Reject neutral shadows and low-contrast color noise.
    mask = cv2.bitwise_and(
        cv2.compare(
            d, (19 if green else 34) if front else (13 if green else 26), cv2.CMP_GT
        ),
        cv2.compare(lead, 43 if front else 25, cv2.CMP_GT),
    )
    mask = cv2.bitwise_and(
        mask,
        cv2.compare(
            d, cv2.convertScaleAbs(lead, alpha=0.16 if green else 0.24), cv2.CMP_GT
        ),
    )
    if cv2.countNonZero(mask) < (65 if front else 1000):
        return None
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE, np.ones((3, 3) if front else (9, 9), np.uint8)
    )
    if not front:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    c = max(cs, key=cv2.contourArea, default=None)
    if c is None:
        return None
    area = cv2.contourArea(c)
    if area < (60 if front else 1000):
        return None
    hull = cv2.convexHull(c)
    if area < 0.36 * cv2.contourArea(hull):
        return None

    def poly(a):
        return cv2.approxPolyDP(a, 0.95 if front else 2.5, True)[:, 0].tolist()

    return [area, poly(c), poly(hull)]


def run(job):
    t, v, path, segs = job
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    for e, lo, hi in segs:
        dest = CACHE / f"{t}-{e}-{v}.npz"
        skip = dest.exists()
        raw = read(t, e, v)
        rows = []
        for i in range(hi - lo):
            if not cap.grab():
                raise RuntimeError(str(path))
            if skip:
                continue
            if raw[i][0]:
                rows.append([True, None, None])
                continue
            ok, im = cap.retrieve()
            assert ok
            ch = cv2.split(im)
            rows.append(
                [
                    False,
                    contour(ch, False, v == "front"),
                    None if t == "lift" else contour(ch, True, v == "front"),
                ]
            )
        if not skip:
            tmp = dest.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, rows=json.dumps(rows, separators=(",", ":")))
            tmp.replace(dest)
    cap.release()


def get(t, e, v):
    with np.load(CACHE / f"{t}-{e}-{v}.npz") as raw:
        return json.loads(str(raw["rows"]))


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(run, [j for t in ["sort", "lift", "stack"] for j in jobs(t)]))
