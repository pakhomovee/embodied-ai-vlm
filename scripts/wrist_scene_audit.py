"""Measure pre-contact cube motion independently from overhead demo masks."""

import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from scripts.demo_motion_samples import ROOT, TASKS, events, jobs

OUT = ROOT / "runs/wrist-fit"


def extract(job):
    task, _view, path, segments = job
    ev = events()
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    result = {}
    for ep, lo, hi in segments:
        assert cap.get(cv2.CAP_PROP_POS_FRAMES) == lo
        tracks = {
            side: ev[task, ep, side]
            for side in ("left", "right")
            if (task, ep, side) in ev
        }
        for t in range(hi - lo):
            if not cap.grab():
                raise RuntimeError(path)
            wanted = [
                (s, c)
                for s, (start, c) in tracks.items()
                if t <= start - 8 and (t % 4 == 0 or t > start - 60)
            ]
            if not wanted:
                continue
            ok, im = cap.retrieve()
            assert ok
            b, g, r = cv2.split(im)
            for s, c in wanted:
                mask = (
                    cv2.subtract(g, cv2.max(b, r)) > 24
                    if c == "green"
                    else cv2.subtract(r, cv2.max(b, g)) > 40
                )
                cs = cv2.findContours(
                    mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )[0]
                if not cs:
                    continue
                m = cv2.moments(max(cs, key=cv2.contourArea))
                if m["m00"] > 100:
                    result.setdefault(f"{task}-{ep}-{s}", []).append(
                        [
                            t,
                            round(m["m10"] / m["m00"], 2),
                            round(m["m01"] / m["m00"], 2),
                            m["m00"],
                        ]
                    )
    cap.release()
    return result


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(3) as pool:
        tracks = {
            k: v
            for batch in pool.map(
                extract, [j for t in TASKS for j in jobs(t) if j[1] == "front"]
            )
            for k, v in batch.items()
        }
    (OUT / "tracks.json").write_text(json.dumps(tracks))
    for k, v in tracks.items():
        a = np.array(v)
        clean = a[a[:, 3] > 0.94 * a[0, 3]]
        if (
            len(clean) >= 3
            and np.linalg.norm(np.median(clean[-3:, 1:3], 0) - a[0, 1:3]) > 3
        ):
            print(k, a[0], clean[-1])
