"""Full wrist stream pass. Match only development landmark patches. Cache image-space evidence."""

from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from scripts.phase4.extract import ROOT, TASKS, jobs, read, rows

OUT = ROOT / "runs/independent"


def templates():
    out = {}
    for task, s, e, i in [("lift", "right", 2, 48), ("sort", "left", 5, 224)]:
        row = next(
            a
            for a in rows("ta-wrist-landmarks.csv")
            if a["task"] == task
            and int(a["episode"]) == e
            and int(a["frame"]) == i
            and a["side"] == s
        )
        for _, view, file, segments in jobs(task):
            if view != ("wrist" if task == "lift" else "left_wrist"):
                continue
            for ep, start, _ in segments:
                if ep != e:
                    continue
                cap = cv2.VideoCapture(str(file))
                cap.set(cv2.CAP_PROP_POS_FRAMES, start + i)
                ok, im = cap.read()
                cap.release()
                assert ok
                out[s] = []
                for name in ["fixed", "moving"]:
                    x, y = [int(row[name + "_" + a]) for a in "xy"]
                    out[s].append(
                        cv2.cvtColor(
                            im[y - 26 : y + 42, x - 36 : x + 36], cv2.COLOR_BGR2GRAY
                        )
                    )
    return out


def run(job, temp):
    t, v, file, segments = job
    s = "left" if v.startswith("left") else "right"
    cap = cv2.VideoCapture(str(file), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_NONE)
    for e, lo, hi in segments:
        dest = OUT / f"cache/{t}-{s}-{e}.npz"
        rep = read(t, e, v)
        jaw = np.zeros((hi - lo, 9))
        lines = []
        for i in range(hi - lo):
            if not cap.grab():
                raise RuntimeError(file)
            if dest.exists() or rep[i][0]:
                continue
            ok, im = cap.retrieve()
            assert ok
            gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
            y = 320 if s == "left" else 355
            for j, patch in enumerate(temp[s]):
                x0, x1 = (105, 305) if j == 0 else (164, 640)
                crop = gray[y:, x0:x1]
                a = cv2.matchTemplate(crop, patch, cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, b) = cv2.minMaxLoc(a)
                a[:, max(0, x - 18) : x + 19] = -1
                jaw[i, 4 * j : 4 * j + 4] = [
                    x + x0 + 36,
                    b + y + 26,
                    score,
                    score - a.max(),
                ]
            jaw[i, -1] = gray.mean()
            small = cv2.resize(gray[:336], (320, 168), interpolation=cv2.INTER_AREA)
            seg = lsd.detect(small)[0]
            if seg is None:
                continue
            for l in seg.reshape(-1, 4):
                u, w = l[:2], l[2:]
                d = w - u
                if d @ d < 32**2:
                    continue
                normal = np.array([-d[1], d[0]]) * 5 / np.linalg.norm(d)
                pts = np.linspace(u, w, 7)[1:-1]
                side = cv2.remap(
                    small,
                    (pts[None] + np.array([normal, -normal])[:, None]).astype("f"),
                    None,
                    cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                dark, light = np.sort(np.median(side, axis=1))
                if dark < 90 and light - dark > 50:
                    lines.append([i, *(2 * l), dark, light])
        if not dest.exists():
            np.savez_compressed(dest, jaw=jaw, lines=np.array(lines).reshape(-1, 7))
    cap.release()


if __name__ == "__main__":
    cv2.setNumThreads(1)
    (OUT / "cache").mkdir(exist_ok=True, parents=True)
    temp = templates()
    work = [job for task in TASKS for job in jobs(task) if job[1] != "front"]
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(lambda job: run(job, temp), work))
