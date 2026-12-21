"""One sequential decode per archive stream, compressed mask contours and review thumbnails."""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from scripts.demo_frame_reuse import ROOT, jobs

OUT = ROOT / "runs/phase4"
OBS = OUT / "observations"
TASKS = ("lift", "stack", "sort")
EV = ROOT / "experiments/records"


def rows(name):
    with (EV / name).open() as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def reuse():
    with (ROOT / "runs/diagnostic/reuse/pairs.csv").open() as f:
        return {
            (r["task"], int(r["episode"]), r["view"], int(r["second_frame"]))
            for r in csv.DictReader(f)
            if int(r["sum_abs_rgb"]) <= 92160
        }


def detect(ch, green, front):
    b, g, r = ch
    diff = cv2.subtract(g, cv2.max(b, r)) if green else cv2.subtract(r, cv2.max(b, g))
    mask = cv2.bitwise_and(
        cv2.compare(diff, 24 if green else 40, cv2.CMP_GT),
        cv2.compare(g if green else r, 55 if green else 65, cv2.CMP_GT),
    )
    cs = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if not cs:
        return None
    c = max(cs, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < (90 if front else 700):
        return None
    hull = cv2.convexHull(c)
    x, y, w, h = cv2.boundingRect(c)
    filled = np.zeros((h, w), np.uint8)
    cv2.drawContours(filled, [hull], -1, 255, -1, offset=(-x, -y))
    mark = cv2.bitwise_and(
        filled,
        cv2.compare(
            cv2.min(
                b[y : y + h, x : x + w],
                r[y : y + h, x : x + w],
            ),
            160,
            cv2.CMP_GT,
        ),
    )
    ink = max(
        cv2.findContours(mark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0],
        key=cv2.contourArea,
        default=None,
    )

    def poly(a, eps):
        return cv2.approxPolyDP(a, eps, True)[:, 0].tolist()

    return [
        area,
        poly(c, 1.3),
        poly(hull, 1.7 if front else 4),
        poly(ink, 2) if ink is not None and cv2.contourArea(ink) > 20 else [],
        x,
        y,
    ]


def extract(job):
    task, view, path, segments = job
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != 30:
        raise ValueError(path)
    for ep, lo, hi in segments:
        dest = OBS / f"{task}-{ep}-{view}.npz"
        assert cap.get(cv2.CAP_PROP_POS_FRAMES) == lo
        skip = dest.exists()
        data = []
        thumbs = []
        for t in range(hi - lo):
            if not cap.grab():
                raise ValueError(path)
            if skip:
                continue
            ok, im = cap.retrieve()
            assert ok and im.shape == (480, 640, 3)
            ch = cv2.split(im)
            data.append(
                [
                    (task, ep, view, t) in reuse(),
                    detect(ch, False, view == "front"),
                    None if task == "lift" else detect(ch, True, view == "front"),
                ]
            )
            thumbs.append(cv2.resize(im, (96, 72), interpolation=cv2.INTER_AREA))
        if not skip:
            tmp = dest.with_suffix(".partial.npz")
            sheet = np.vstack(thumbs)
            enc = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 70])
            assert enc[0]
            np.savez_compressed(
                tmp,
                features=np.frombuffer(
                    json.dumps(data, separators=(",", ":")).encode(), np.uint8
                ),
                thumbs=enc[1],
            )
            tmp.replace(dest)
    cap.release()
    print(task, view, segments[-1][0], flush=True)


def read(task, ep, view, images=False):
    with np.load(OBS / f"{task}-{ep}-{view}.npz") as f:
        if images:
            return cv2.imdecode(f["thumbs"], 1).reshape(-1, 72, 96, 3)
        return json.loads(f["features"].tobytes())


if __name__ == "__main__":
    cv2.setNumThreads(1)
    OBS.mkdir(exist_ok=True, parents=True)
    reuse()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(extract, [j for t in TASKS for j in jobs(t)]))
