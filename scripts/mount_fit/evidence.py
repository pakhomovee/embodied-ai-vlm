"""Measure side-view hardware ratios and recover moving right grids from raw images."""

import csv
import hashlib
import json
from zipfile import ZipFile

import cv2
import numpy as np

from console.geometry import FIX
from scripts import ta_session_audit as ta
from scripts.geometry_fit import B
from scripts.paired_arm.common import ROOT

OUT = ROOT / "runs/mount-fit"
SRC = OUT / "source"
# Original pixels, manual seeds. Long rear edge of carrier and two lens rim endpoints.
# Ignore the obscured transverse dimension. Products are projected ratios, not surveyed lengths.
MARKS = {
    "8570_left": [[1016, 845], [855, 1149], [770, 883], [725, 980]],
    "8571_left": [[1016, 989], [855, 1294], [770, 1029], [725, 1124]],
    "8572_right": [[1047, 314], [1157, 440], [1008, 433], [1048, 475]],
    "8573_right": [[950, 579], [992, 704], [912, 665], [931, 706]],
    "8574_right": [[760, 265], [839, 416], [710, 383], [735, 435]],
}


def line(im, a, b):
    v = b - a
    v = v / np.linalg.norm(v)
    n = np.array([-v[1], v[0]])
    xy = np.linspace(a, b, 100)[10:-10, None, :] + n * np.arange(-9, 10)[None, :, None]
    gray = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (3, 3), 1)
    pixels = cv2.remap(gray, xy.astype("f"), None, cv2.INTER_LINEAR).astype(float)
    i = np.argmax(abs(np.gradient(pixels, axis=1)), 1)
    points = xy[np.arange(len(i)), i]
    vx, vy, x, y = cv2.fitLine(
        points.astype("f"), cv2.DIST_HUBER, 0, 0.01, 0.01
    ).ravel()
    d = np.array([vx, vy])
    center = np.array([x, y])
    return center + np.outer((np.stack([a, b]) - center) @ d, d)


def photos():
    out = {}
    local = (FIX - B[:3, 3] * 1000) @ B[:3, :3]
    side = local[FIX[:, 1] > 53]
    span = float(np.ptp(side[:, 1]))
    for k, raw in MARKS.items():
        path = SRC / f"IMG_{k}.jpg"
        im = cv2.imread(str(path))
        assert im.shape[1] == 1206
        ab, cd = [line(im, *p) for p in np.array(raw, float).reshape(2, 2, 2)]
        v = ab[1] - ab[0]
        n = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        rim = cd[1] - cd[0]
        out[k] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "seeds": raw,
            "refined": np.vstack([ab, cd]).tolist(),
            "rim_edge_deg": float(
                np.rad2deg(np.arcsin(abs(rim @ n) / np.linalg.norm(rim)))
            ),
            "apparent_depth_mm": float(
                abs((cd.mean(0) - ab.mean(0)) @ n) * span / np.linalg.norm(v)
            ),
            "apparent_diameter_mm": float(
                span * np.linalg.norm(rim) / np.linalg.norm(v)
            ),
        }
    return out


def grids():
    with ZipFile(SRC / "ta-session-20261217.zip") as z:
        rows = list(csv.DictReader(z.read("captures.csv").decode().splitlines()))
        d = rows[10]["folder"]
        meta = json.loads(z.read(d + "/calibration.json"))
        pose = np.r_[
            meta["camera_center_mm"],
            cv2.Rodrigues(np.array(meta["world_to_cv_rotation"]).T @ ta.c.CV_FROM_SIM)[
                0
            ].ravel(),
        ]
        ref = ta.image(z, d, "front")
        result = {}
        for row in rows:
            folder = row["folder"]
            if folder + "/right_wrist.png" not in z.namelist():
                continue
            im = ta.image(z, folder, "front")
            try:
                _, warp = ta.tape_registration(ref, im)
                quality, _ = ta.locate(im, pose, warp)
            except (ValueError, cv2.error):
                continue
            q = np.array(
                json.loads(z.read(folder + "/capture.json"))["state"]["right_arm"]
            )
            hit = ta.c.wrist_checker(
                ta.image(z, folder, "right_wrist")[:, :, ::-1].copy(),
                q,
                "sort",
                "right",
                quality,
            )
            if hit is not None:
                result[row["local_time"][11:19]] = hit
    assert len(result) == 13
    return result


def main():
    photo = photos()
    data = grids()
    selected = ["16:36:09", "16:36:45", "16:39:58", "16:40:23", "16:44:18"]
    samples = [data[k] for k in selected]
    lens = ta.fit_lens(samples)
    out = {
        "photos": photo,
        "lens": lens,
        "representatives": selected,
        "grids": {k: [a.tolist() for a in v] for k, v in data.items()},
    }
    (OUT / "evidence.json").write_text(json.dumps(out, indent=2))
    print(lens)
    for k, v in photo.items():
        print(k, *[round(x, 2) for x in list(v.values())[-3:]])
    for k, q in data.items():
        print(k, len(q[1]), q[0].round(1))


if __name__ == "__main__":
    main()
