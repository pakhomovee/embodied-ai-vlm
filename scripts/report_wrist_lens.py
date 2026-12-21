"""Publish paired GPU comparisons. Diagnose within-approach consistency separately."""

import json
from pathlib import Path

import cv2
import numpy as np
from omegaconf import OmegaConf

from scripts.fit_arm_geometry import unpack
from scripts.fit_wrist_lens import DOC, OUT, ROOT, load, subset, support
from scripts.report_demo_motion import stats


def position_check(task, side):
    """Fit an equivalent planar shift on early frames only. Never used by the renderer."""
    w, _ = load(task, side)
    model = OmegaConf.load(ROOT / f"configs/wrist_fit/{task}.yaml").arm.ta[side]
    x = unpack(model)
    result = {}
    for i in np.unique(w.ep[~w.train]):
        ids = np.flatnonzero(w.ep == i)
        if len(ids) < 8:
            continue
        order = ids[np.argsort(w.t[ids])]
        train, test = np.array_split(order, 2)

        def error(delta, ids, x=x, side=side, w=w):
            q, xyz, obs, trunc = subset(w, ids)
            return support(
                x, side, model.wrist_k1, (q, xyz + np.r_[delta, 0.0], obs, trunc)
            )

        d = np.zeros(2)
        for _ in range(10):
            r = error(d, train).ravel()
            J = np.column_stack(
                [(error(d + h, train).ravel() - r) * 100 for h in np.eye(2) * 0.01]
            )
            wt = 1 / np.hypot(1, r / 20)
            step = np.linalg.solve(J.T @ (wt[:, None] * J) + np.eye(2), -J.T @ (wt * r))
            d = np.clip(d + step, -40, 40)
            if np.linalg.norm(step) < 0.001:
                break
        result[int(i)] = {
            "equivalent_mm": d.round(2).tolist(),
            "late_outline_px": [
                round(float(np.median(np.mean(abs(error(v, test)), 1))), 2)
                for v in (np.zeros(2), d)
            ],
        }
    return result


def publish():
    data = json.loads((OUT / "renders.json").read_text())
    html = Path(__file__).with_name("demo_motion.html").read_text()
    html = (
        html.replace("Phase 3", "Phase 3b")
        .replace("Phase 1", "Phase 3a")
        .replace(
            "options(task,data.map(x=>x.task));chooseTask()",
            "options(task,data.map(x=>x.task));chooseTask();view.value='left_wrist';chooseView()",
        )
    )
    (OUT / "index.html").write_text(html.replace("/*DATA*/", json.dumps(data)))
    report = {}
    for task in ("sort", "lift", "stack"):
        report[task] = {}
        for v in sorted({s["view"] for s in data if s["task"] == task}):
            rows = [s for s in data if s["task"] == task and s["view"] == v]
            m = stats(rows)
            print(task, v, m)
            if v != "front":
                check = position_check(task, "left" if v == "left_wrist" else "right")
                print(
                    "equivalent shift and later median errors",
                    np.median(
                        [np.linalg.norm(r["equivalent_mm"]) for r in check.values()]
                    ),
                    np.median([r["late_outline_px"] for r in check.values()], 0),
                )
                m["sensitivity"] = check
            report[task][v] = m
    DOC.with_name("wrist-render.json").write_text(json.dumps(report, indent=2))
    tile = np.full((48 + 4 * 300, 1080, 3), (34, 27, 16), np.uint8)

    def label(msg, x, y):
        cv2.putText(
            tile,
            msg,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.61,
            (228, 236, 237),
            1,
            cv2.LINE_AA,
        )

    for j, title in enumerate(
        ["Original demo", "Before  /  Phase 3a", "After  /  Phase 3b"]
    ):
        label(title, 360 * j + 12, 31)
    for i, (side, ep) in enumerate(
        [("left", 3), ("right", 3), ("left", 68), ("left", 8)]
    ):
        r = next(
            r
            for r in data
            if r["task"] == "sort"
            and r["episode"] == ep
            and r["view"] == side + "_wrist"
            and r["dt"] == -12
        )
        y = 48 + i * 300
        tile[y : y + 270] = cv2.resize(
            cv2.imread(str(OUT / r["file"])), (1080, 270), interpolation=cv2.INTER_AREA
        )
        label(
            f"{side.title()} wrist    /    Sort {ep:02d}    /    frame {r['t']}                       Center error    {r['errors'][0]} px   to   {r['errors'][1]} px",
            10,
            y + 292,
        )
    cv2.imwrite(str(OUT / "comparison.jpg"), tile, [cv2.IMWRITE_JPEG_QUALITY, 96])


if __name__ == "__main__":
    publish()
