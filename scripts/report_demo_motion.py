"""Publish paired GPU results and an offline viewer with an adjustable split."""

import json
from pathlib import Path

import cv2
import numpy as np

from scripts.fit_demo_motion import OUT, REPORT


def stats(rows):
    pairs = [s for s in rows if None not in s["errors"]]
    a = np.array([s["errors"] for s in pairs])
    ep = np.array([s["episode"] for s in pairs])
    episodes = np.unique(ep)
    medians = np.array([np.median(a[ep == e], axis=0) for e in episodes])
    return {
        "n": len(a),
        "total": len(rows),
        "median": np.median(a, axis=0).round(2).tolist(),
        "p90": np.percentile(a, 90, axis=0).round(2).tolist(),
        "episodes": len(episodes),
        "improved_episodes": int(sum(medians[:, 1] < medians[:, 0])),
    }


def publish():
    data = json.loads((OUT / "renders.json").read_text())
    html = Path(__file__).with_name("demo_motion.html").read_text()
    (OUT / "index.html").write_text(html.replace("/*DATA*/", json.dumps(data)))
    report = {}
    for task, views in json.loads(REPORT.read_text()).items():
        report[task] = {}
        for v in views:
            rows = [r for r in data if r["task"] == task and r["view"] == v]
            if not rows:
                continue
            report[task][v] = stats(rows)
            print(task, v, report[task][v])
    REPORT.with_name("demo-render.json").write_text(json.dumps(report, indent=2))
    tile = np.full((3 * 275 + 48, 960, 3), (34, 27, 16), np.uint8)

    def label(msg, x, y):
        cv2.putText(
            tile,
            msg,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.57,
            (228, 236, 237),
            1,
            cv2.LINE_AA,
        )

    for j, title in enumerate(
        ["Real demonstration", "Before  /  Phase 1", "After  /  Phase 3"]
    ):
        label(title, 320 * j + 10, 29)
    for i, (side, v) in enumerate(
        [("right", "front"), ("left", "left_wrist"), ("right", "right_wrist")]
    ):
        r = next(
            r
            for r in data
            if r["task"] == "sort"
            and r["episode"] == 3
            and r["view"] == v
            and r["side"] == side
            and r["dt"] == -24
        )
        y = 48 + i * 275
        im = cv2.imread(str(OUT / r["file"]))
        tile[y : y + 240] = cv2.resize(im, (960, 240), interpolation=cv2.INTER_AREA)
        label(
            f"{v.replace('_', ' ').title()}    /    Sort 03    /    frame {r['t']}",
            10,
            y + 23 + 240,
        )
    cv2.imwrite(str(OUT / "comparison.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, 96])


if __name__ == "__main__":
    publish()
