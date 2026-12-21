"""Measure the steep inner pad boundaries independently of any fitted jaw model."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from scripts.geometry_samples import events
from scripts.paired_arm.common import recorded, sides

from .extract import OUT, TASKS, jobs, read


def detect(gray, left):
    y = 404 if left else 433
    # Change of intensity across a vertical edge with a 10 px blur band.
    v = cv2.blur(gray[y : y + 40], (5, 5)).astype("f")
    d = v[:, 12:] - v[:, :-12]
    result = []
    for lo, hi, sign in [(169, 233, 1), (200 if left else 255, 628, -1)]:
        a = d[:, lo - 6 : hi - 6] * sign
        curve = a.mean(0)
        x = int(curve.argmax())
        score = curve[x]
        consistency = np.mean(a[:, x] > 12)
        curve[max(0, x - 19) : x + 20] = -1
        result.extend([lo + x, score, score - curve.max(), consistency])
    return result


def select(t, s, e, n, rep):
    q = recorded(t, e, s)[:, 5]
    start = events().get((t, e, s), (n,))[0]
    speed = np.gradient(q)
    valid = np.array([not a[0] for a in rep])
    rng = np.random.default_rng(42 + e)
    picks = []
    for mask in [
        speed > 0.25,
        speed < -0.25,
        (np.arange(n) > start) & (q > 23) & (q < 38),
        q <= np.percentile(q, 20),
        q >= np.percentile(q, 80),
    ]:
        ix = np.flatnonzero(valid & mask)
        if ix.size:
            i = int(rng.choice(ix))
            picks.append(i)
            valid[max(0, i - 3) : i + 4] = False
    return picks


def run(job):
    t, v, file, segments = job
    s = "left" if v.startswith("left") else "right"
    cap = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    for e, lo, hi in segments:
        dest = OUT / f"edge/{t}-{s}-{e}.npz"
        rep = read(t, e, v)
        picks = select(t, s, e, hi - lo, rep)
        edge = np.zeros((hi - lo, 8))
        for i in range(hi - lo):
            if not cap.grab():
                raise RuntimeError(file)
            if dest.exists() or rep[i][0]:
                continue
            ok, im = cap.retrieve()
            assert ok
            edge[i] = detect(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), s == "left")
            if i in picks:
                cv2.imwrite(
                    str(OUT / f"review/{t}-{s}-{e}-{i}.jpg"),
                    im,
                    [cv2.IMWRITE_JPEG_QUALITY, 92],
                )
        if not dest.exists():
            np.savez_compressed(dest, edge=edge, picks=picks)
    cap.release()


if __name__ == "__main__":
    cv2.setNumThreads(1)
    for d in ["edge", "review"]:
        (OUT / d).mkdir(parents=True, exist_ok=True)
    for task in TASKS:
        for side in sides(task):
            recorded(task, 0, side)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(run, [j for t in TASKS for j in jobs(t) if j[1] != "front"]))
