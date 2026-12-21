"""Dense camera measurements around demo approaches. No logged actions as pose labels."""

import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from omegaconf import OmegaConf

from scripts.geometry_fit import (
    boards,
    contour,
    detect,
    events,
    joints,
    pixels,
    templates,
    top,
)
from scripts.geometry_samples import ROOT, jobs

OUT = ROOT / "runs/demo-motion"
TASKS = ("sort", "lift", "stack")


def baseline(task):
    return OmegaConf.to_container(
        OmegaConf.load(ROOT / "configs/geometry" / f"{task}.yaml")
    )


def extract(job):
    task, view, path, segments = job
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != 30:
        raise RuntimeError(path)
    rows = []
    ev = events()
    models = baseline(task)["arm"]["ta"]
    try:
        for ep, lo, hi in segments:
            assert cap.get(cv2.CAP_PROP_POS_FRAMES) == lo
            q = joints(task)[ep]
            assert len(q) == hi - lo
            schedule = {}
            for side, m in models.items():
                if (task, ep, side) not in ev or view not in (
                    "front",
                    "wrist",
                    side + "_wrist",
                ):
                    continue
                start, color = ev[task, ep, side]
                ts = np.arange(
                    max(6, start - 50),
                    min(len(q) - 6, start + (26 if view == "front" else -7)),
                )
                angles = q[ts, :6] if side == "left" else q[ts, -6:]
                uv = (
                    pixels(boards(angles, side, m), top(task, ep < 49))
                    if view == "front"
                    else [None] * len(ts)
                )
                for t, corners in zip(ts, uv, strict=True):
                    schedule.setdefault(int(t), []).append(
                        (side, color, start, corners)
                    )
            for t in range(hi - lo):
                if not cap.grab():
                    raise RuntimeError(path)
                if t not in schedule:
                    continue
                ok, im = cap.retrieve()
                assert ok
                for side, color, start, uv in schedule[t]:
                    score = 1.0
                    if uv is not None:
                        match = detect(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), uv)
                        if match is None:
                            continue
                        score, pts = match
                        pts = pts.tolist()
                    elif color in ("red", "green"):
                        pts = contour(im, color == "green")
                        if pts is None:
                            continue
                    else:
                        continue
                    rows.append(
                        {
                            "task": task,
                            "ep": int(ep),
                            "side": side,
                            "t": t,
                            "dt": t - start,
                            "view": view,
                            "score": score,
                            "points": pts,
                        }
                    )
    finally:
        cap.release()
    print(task, view, len(rows), flush=True)
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    templates()
    for task in TASKS:
        joints(task)
        top(task, False)
        top(task, True)
        with ThreadPoolExecutor(3) as pool:
            rows = [r for group in pool.map(extract, jobs(task)) for r in group]
        (OUT / f"{task}.json").write_text(json.dumps(rows))
