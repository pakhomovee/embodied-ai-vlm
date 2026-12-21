"""Freeze paired native-camera metrics, frame sheets and fitted coordinates."""

import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.fit_arm_geometry import GROUPS, g, model
from scripts.geometry_fit import joints
from scripts.geometry_samples import OUT, ROOT, events, frame
from scripts.inspect_wrist_pickup import boundary
from scripts.validate_arm_geometry import EXAMPLES
from so101.simulator.image_stages import image_stages

DEST = ROOT / "experiments/records/camera-diagnostic"


def gap_report():
    values = {}
    for task, side in GROUPS:
        m = model(task, side)
        vals = np.array(
            [
                joints(t)[ep][start + 2, 5 if s == "left" else -1]
                for (t, ep, s), (start, _) in events().items()
                if (t, s) == (task, side)
            ]
        )

        def gap(pct, m=m):
            angle = -0.174533 + np.deg2rad(
                (pct - m["lower_pct"]) * m["span_ticks"][5] / 100 * 360 / 4095
            )
            rot = g.PIV[:3, :3] @ cv2.Rodrigues(np.array([0.0, 0.0, angle]))[0]
            pts = g.MOV @ rot.T + g.PIV[:3, 3]
            return pts[pts[:, 2] < -94, 0].min() - g.FIX[g.FIX[:, 2] < -94, 0].max()

        values[task + "_" + side] = [
            len(vals),
            float(np.median(vals)),
            float(gap(np.median(vals))),
        ]
    return values


def pairs(profile):
    folder = OUT / profile
    result = []
    for f in sorted((folder / "after").glob("*.json")):
        a, b = [
            json.loads((folder / stage / f.name).read_text())
            for stage in ("before", "after")
        ]
        for old, new in zip(a, b, strict=True):
            for k in ("task", "episode", "t", "side", "mode", "view", "dt"):
                assert old[k] == new[k]
            result.append((old, new))
    return result


def summarize(rows):
    groups = {}
    for a, b in rows:
        stage = a["mode"]
        if stage == "physics" and a["view"] != "front":
            stage += "-" + ("approach" if a["dt"] < 0 else str(a["dt"]))
        key = " ".join((a["task"], stage, a["view"]))
        groups.setdefault(key, []).append((a, b))
    summary = {}
    for k, data in groups.items():
        e = np.array([[r["center"] for r in ab] for ab in data], float)
        keep = np.isfinite(e).all(1)
        summary[k] = {
            "total": len(data),
            "paired": int(keep.sum()),
            "median_px": np.median(e[keep], 0).tolist() if keep.any() else None,
            "p90_px": np.percentile(e[keep], 90, axis=0).tolist()
            if keep.any()
            else None,
            "mae": np.mean([[r["mae"] for r in ab] for ab in data], 0).tolist(),
        }
    return summary


def make_gallery(rows):
    gallery = []
    folder = OUT / "station_8490"
    for a, b in rows:
        task, ep, t, view, mode = [
            a[k] for k in ("task", "episode", "t", "view", "mode")
        ]
        if (task, ep) not in EXAMPLES or (mode == "reset" and a["side"] == "left"):
            continue
        key = f"{task}-{ep}-{t}-{mode}-{view}"
        images = [cv2.imread(str(frame(task, ep, view, t)))] + [
            cv2.imread(str(folder / s / (key + ".png"))) for s in ("before", "after")
        ]
        assert all(im.shape == (480, 640, 3) for im in images)
        name = "sheets/" + key + ".png"
        assert cv2.imwrite(str(OUT / name), np.hstack(images))
        rec = {
            "key": key,
            "file": name,
            "task": task,
            "episode": ep,
            "frame": t,
            "view": view,
            "mode": mode,
            "px": [a["center"], b["center"]],
        }
        if view != "front":
            rec["edge"] = [boundary(im, a["side"] == "left")[0] for im in images]
        gallery.append(rec)
        resized = []
        for im in images:
            stages = image_stages({view: im[:, :, ::-1]})
            assert np.array_equal(stages.raw_camera[view], stages.console_image[view])
            resized.append(stages.policy_input[view].transpose(1, 2, 0)[:, :, ::-1])
        assert cv2.imwrite(str(OUT / 'policy' / (key+'.png')),np.hstack(resized))
    html = Path(__file__).with_name("arm_geometry.html").read_text()
    (OUT / "index.html").write_text(html.replace("/*DATA*/", json.dumps(gallery)))
    for title, keys in [
        (
            "overhead",
            [
                "sort-43-62-static-front",
                "sort-3-87-static-front",
                "sort-43-165-static-front",
            ],
        ),
        (
            "wrists",
            [
                "sort-43-76-physics-right_wrist",
                "sort-43-179-physics-left_wrist",
                "sort-68-110-physics-right_wrist",
                "sort-68-245-physics-left_wrist",
            ],
        ),
    ]:
        header = np.full((48, 1440, 3), 32, np.uint8)
        for i, label in enumerate(["Recording", "Previous", "Calibrated"]):
            cv2.putText(
                header,
                label,
                (480 * i + 16, 33),
                0,
                0.8,
                (250, 250, 250),
                2,
                cv2.LINE_AA,
            )
        sheets = [header]
        for k in keys:
            row = cv2.resize(
                cv2.imread(str(OUT / "sheets" / f"{k}.png")),
                (1440, 360),
                interpolation=cv2.INTER_AREA,
            )
            sheets.append(row)
        cv2.imwrite(
            str(OUT / (title + ".jpg")),
            np.vstack(sheets),
            [cv2.IMWRITE_JPEG_QUALITY, 96],
        )
    return {
        r["key"]: r["edge"]
        for r in gallery
        if r.get("edge")
        and r["mode"] == "physics"
        and r["frame"] in (76, 179, 110, 245)
    }


def main():
    (OUT / "sheets").mkdir(exist_ok=True)
    (OUT / "policy").mkdir(exist_ok=True)
    data = pairs("station_8490")
    assert len({(a["task"], a["episode"]) for a, b in data}) == 50
    result = {
        "primary": summarize(data),
        "secondary_examples": summarize(pairs("station_8491")),
        "jaw_mm": gap_report(),
        "edge_rows": make_gallery(data),
    }
    with (OUT / "outcomes.csv").open() as f:
        outcomes = list(csv.DictReader(f))
        assert len(outcomes) == 50
        result["outcomes"] = outcomes
    for name in ("fit", "station"):
        result[name] = json.loads((OUT / (name + ".json")).read_text())
    for name, rows in [
        ("before", [a for a, b in data]),
        ("after", [b for a, b in data]),
    ]:
        path = DEST / ("geometry-" + name + ".csv")
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        result[name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (DEST / "geometry.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
