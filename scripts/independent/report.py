"""Publish diagnostic measurements and the evidence viewer."""

import hashlib
import json
from pathlib import Path

import cv2
import duckdb
import numpy as np

from scripts.paired_arm.common import ROOT

from .extract import OUT, TASKS


def read(name):
    return json.loads((OUT / (name + ".json")).read_text())


def sheet(items):
    result = []
    for group in read("jaw"):
        row = []
        for kind in ["marks", "tape"]:
            candidates = [x for x in items if x["group"] == group and x[kind]]
            for x in candidates[:: max(1, len(candidates) // 3)][:3]:
                img = cv2.imread(str(OUT / "review" / x["file"]))
                if kind == "marks":
                    for coord, color in [
                        (x["before"], (0, 120, 255)),
                        (x["after"], (255, 230, 0)),
                        (x["marks"][2:], (255, 0, 240)),
                    ]:
                        cv2.drawMarker(
                            img,
                            tuple(np.rint(coord).astype(int)),
                            color,
                            cv2.MARKER_CROSS,
                            14,
                            2,
                        )
                    u = int(np.clip(x["marks"][2], 100, 540))
                    crop = img[-130:, u - 100 : u + 100]
                else:
                    for a, b, c, d, *_ in x["tape"]:
                        cv2.line(
                            img, (int(a), int(b)), (int(c), int(d)), (0, 255, 255), 4
                        )
                    crop = cv2.resize(img[:416], (200, 130))
                row.append(crop)
        result.append(np.hstack(row))
    cv2.imwrite(str(OUT / "sample.jpg"), np.vstack(result))


def main():
    report = {k: read(k) for k in ["jaw", "tape", "periods", "mechanics", "clearance"]}
    items = read("review")
    assert sum(bool(a["marks"]) for a in items) == 56
    sheet(items)
    report["config_sha256"] = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for profile in ["wrist_fit", "mount_fit", "unified"]
        for p in (ROOT / "configs" / profile).glob("*.yaml")
    }
    report["seed"] = 42
    report["decision"] = "Retain Phase 3b. No hardware correction verified."
    rng = np.random.default_rng(42)
    checks = []
    for t, task in enumerate(TASKS):
        for left in range(2 if task == "sort" else 1):
            for tape in [0, 1]:
                for start in [0, 49] if task == "sort" else [0]:
                    period = (
                        ("episode<49" if start == 0 else "episode>=49")
                        if task == "sort"
                        else "true"
                    )
                    data = duckdb.sql(
                        f"""select baseline,zeros,combined from '{OUT}/calibration_metrics.parquet' where task={t} and "left"={left} and tape={tape} and episode%5=3 and {period} order by episode"""
                    ).fetchnumpy()
                    n = len(data["baseline"])
                    if n == 0:
                        continue
                    idx = rng.integers(0, n, (2000, n))

                    def effect(k, data=data, idx=idx, n=n):
                        delta = data[k] - data["baseline"]
                        if n < 3:
                            return [float(np.median(delta)), None, None]
                        return [
                            float(np.median(delta)),
                            *np.percentile(
                                np.median(delta[idx], axis=1), [2.5, 97.5]
                            ).tolist(),
                        ]

                    checks.append(
                        {
                            "task": task,
                            "left": left,
                            "tape": tape,
                            "start": start,
                            "n": n,
                            "zeros": effect("zeros"),
                            "combined": effect("combined"),
                        }
                    )
    report["episode_change"] = checks
    (ROOT / "experiments/records/independent.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    page = Path(__file__).with_name("viewer.html").read_text()
    (OUT / "index.html").write_text(
        page.replace("__ITEMS__", json.dumps(items)).replace(
            "__REPORT__", json.dumps(report)
        )
    )


if __name__ == "__main__":
    main()
