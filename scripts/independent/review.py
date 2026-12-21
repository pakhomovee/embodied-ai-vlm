"""Generate offline evidence for review with no fitted changes to the simulator."""

import json
from collections import defaultdict

import cv2
import duckdb
import numpy as np

from scripts.paired_arm.common import recorded

from .extract import OUT, TASKS, jobs, read, rows
from .jaw import baseline, design, lut, r


def main():
    report = json.loads((OUT / "jaw.json").read_text())
    marks = {}
    for v in rows("ta-wrist-landmarks.csv"):
        if v["split"] != "test":
            continue
        marks[v["task"], v["side"], int(v["episode"]), int(v["frame"])] = [
            float(v[k]) for k in ["fixed_x", "fixed_y", "moving_x", "moving_y"]
        ]
    tape = defaultdict(list)
    for task, left, e, i, *seg in duckdb.sql(
        f"""select task,"left",episode,frame,segment_0,segment_1,segment_2,segment_3,wrist_fit,axis,edge from '{OUT}/tape_observations.parquet' order by all"""
    ).fetchall():
        tape[TASKS[int(task)], "left" if left else "right", int(e), int(i)].append(seg)
    images = OUT / "review"
    keys = set(marks)
    rng = np.random.default_rng(42)
    for group in report:
        candidates = [k for k in tape if "-".join(k[:2]) == group]
        keys.update(
            candidates[i] for i in rng.choice(len(candidates), 50, replace=False)
        )
    for t in TASKS:
        for _, view, file, segments in jobs(t):
            if view == "front":
                continue
            s = "left" if view.startswith("left") else "right"
            cap = cv2.VideoCapture(str(file))
            for e, lo, hi in segments:
                for key in sorted(keys):
                    if key[:3] != (t, s, e):
                        continue
                    dest = images / ("-".join(map(str, key)) + ".jpg")
                    if dest.exists():
                        continue
                    cap.set(cv2.CAP_PROP_POS_FRAMES, lo + key[3])
                    ok, im = cap.read()
                    assert ok
                    cv2.imwrite(str(dest), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
            cap.release()
    result = []
    for group, record in report.items():
        t, s = group.split("-")
        fixed, angles, pix = lut(t, s)
        lo, k, _bounds = baseline(t, s)
        for e in range(50 if t == "lift" else 100):
            q = recorded(t, e, s)[:, 5]
            rep = read(t, e, s + "_wrist" if t == "sort" else "wrist")
            preds = []
            for name in ["timed", "direction"]:
                model = record["models"][name]
                u = r.shift(q, model["lag"])
                a = lo + k * u + design(u, np.gradient(q)) @ model["parameters"]
                preds.append(np.stack([np.interp(a, angles, col) for col in pix.T], 1))
            for file in images.glob(f"{group}-{e}-*.jpg"):
                i = int(file.stem.split("-")[-1])
                key = t, s, e, i
                result.append(
                    {
                        "group": group,
                        "e": e,
                        "i": i,
                        "file": file.name,
                        "repeated": bool(rep[i][0]),
                        "measured": round(float(q[i]), 3),
                        "fixed": fixed.round(2).tolist(),
                        "before": preds[0][i].round(2).tolist(),
                        "after": preds[1][i].round(2).tolist(),
                        "marks": marks.get(key),
                        "tape": tape.get(key, []),
                    }
                )
    result.sort(key=lambda x: (not x["marks"], x["group"], x["e"], x["i"]))
    (OUT / "review.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
