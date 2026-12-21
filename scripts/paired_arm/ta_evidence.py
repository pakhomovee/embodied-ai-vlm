"""Audit every stored wrist image, independent of the original calibration acceptance."""

import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

from scripts import ta_session_audit as ta
from scripts.geometry_samples import frame

from .common import OUT, ROOT


def saddles(im):
    # Prior-free two-colour checker intersections, irrespective of grid orientation.
    gray = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (0, 0), 2)
    peaks = cv2.goodFeaturesToTrack(gray, 250, 0.005, 12, blockSize=9)
    if peaks is None:
        return []
    pts = peaks[:, 0]
    ok = np.zeros(len(pts), bool)
    for r in [9, 16, 28, 44]:
        a = np.arange(32) * np.pi / 16
        xy = pts[:, None] + r * np.stack([np.cos(a), np.sin(a)], axis=1)
        v = cv2.remap(
            gray,
            xy.astype("f"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        ).astype(float)
        for k in range(8):
            sample = np.roll(v, k, axis=1).reshape(-1, 4, 8)[:, :, 1:7].mean(2)
            contrast = abs(sample[:, ::2].mean(1) - sample[:, 1::2].mean(1))
            mismatch = abs(sample[:, :2] - sample[:, 2:]).max(1)
            ok |= (
                (contrast > 95)
                & (mismatch < 42)
                & ((pts > r) & (pts < [640 - r, 480 - r])).all(1)
            )
    return pts[ok].tolist()


def finger(im):
    # Upper sloping boundary of the fixed jaw. Reject weak and non-linear profiles.
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    roi = cv2.GaussianBlur(gray, (0, 0), 4)[350:466, 110:181].astype(float)
    slope = -np.gradient(roi, axis=0)
    peaks = slope.argmax(0)
    good = (slope.max(0) > 1.8) & (peaks > 3) & (peaks < 111)
    if good.sum() < 55:
        return None
    x = np.arange(len(peaks))[good] - 35
    y = peaks[good] + 350
    m, b = np.polyfit(x, y, 1)
    if not -1.3 < m < -0.35 or np.median(abs(y - m * x - b)) > 3:
        return None
    return float(b)


def audit():
    home = Path.home()
    with (
        ZipFile(home / "Downloads/ta-session-20261217.zip") as z,
        ZipFile(home / "calibration-20261217.zip") as small,
    ):
        assert z.testzip() is None and small.testzip() is None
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
        index = {a["folder"]: a["local_time"] for a in rows}
        folders = sorted(
            [
                n.rsplit("/", 1)[0]
                for n in z.namelist()
                if n.endswith("/left_wrist.png")
            ],
            key=lambda d: index.get(d, ""),
        )
        report = []
        panels = []
        for folder in folders:
            data = json.loads(z.read(folder + "/capture.json"))
            q = data["state"]
            top, left, right = [
                ta.image(z, folder, s) for s in ["front", "left_wrist", "right_wrist"]
            ]
            record = {
                "time": index.get(folder),
                "folder": folder,
                "left_deg_pct": q["left_arm"],
                "sha256": hashlib.sha256(left).hexdigest(),
                "edge_y_at_x145": finger(left),
                "matches": {},
            }
            for s, img in [("left", left), ("right", right)]:
                record[s + "_saddles"] = saddles(img)
                ok, p = cv2.findChessboardCornersSB(
                    cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
                    (3, 3),
                    flags=cv2.CALIB_CB_EXHAUSTIVE,
                )
                record[s + "_partial"] = bool(ok)
                if ok:
                    pts = p.reshape(-1, 2)
                    record[s + "_candidate_xy"] = pts.tolist()
                    record[s + "_pitch_px"] = float(
                        np.median(
                            np.linalg.norm(
                                np.diff(pts.reshape(3, 3, 2), axis=1), axis=2
                            )
                        )
                    )
            try:
                _, warp = ta.tape_registration(ref, top)
                quality, _ = ta.locate(top, pose, warp)
                record["grid"] = quality
                for s, img in [("left", left), ("right", right)]:
                    result = ta.c.wrist_checker(
                        img[:, :, ::-1].copy(),
                        np.array(q[s + "_arm"]),
                        "sort",
                        s,
                        quality,
                    )
                    record["matches"][s] = len(result[1]) if result is not None else 0
            except (ValueError, cv2.error) as error:
                record["reason"] = str(error)[:100]
            report.append(record)
            panel = np.hstack(
                [
                    cv2.resize(im, (176, 132), interpolation=cv2.INTER_AREA)
                    for im in [top, left, right]
                ]
            )
            label = np.full((22, 528, 3), 30, np.uint8)
            cv2.putText(
                label,
                index[folder][11:19]
                + "   TOP                         LEFT                       RIGHT",
                (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (245, 245, 245),
                1,
                cv2.LINE_AA,
            )
            panels.append(np.vstack([label, panel]))
        duplicates = [
            hashlib.sha256(
                cv2.imdecode(np.frombuffer(small.read(n), np.uint8), 1)
            ).hexdigest()
            for n in small.namelist()
            if n.endswith("left_wrist.png")
        ]
        assert set(duplicates) <= {a["sha256"] for a in report}
        assert cv2.imwrite(
            str(OUT / "ta-triplets.jpg"),
            np.hstack([np.vstack(panels[:9]), np.vstack(panels[9:])]),
        )
        demo = {
            i: finger(cv2.imread(str(frame("sort", i, "left_wrist", 0))))
            for i in range(100)
        }
        result = {
            "captures": report,
            "additional_left_hashes": duplicates,
            "demo_first_edge_y_at_x145": demo,
        }
        (ROOT / "experiments/records/paired-ta.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )
        for s in ("left", "right"):
            print(
                s,
                sum(a[s + "_partial"] for a in report),
                sum(len(a[s + "_saddles"]) for a in report),
                sum(a["matches"].get(s, 0) > 0 for a in report),
            )
        for v in [[a["edge_y_at_x145"] for a in report], list(demo.values())]:
            clean = [x for x in v if x is not None]
            print(len(clean), np.percentile(clean, [10, 50, 90]) if clean else [])
        print(np.ptp([r["left_deg_pct"] for r in report if "grid" in r], axis=0))


if __name__ == "__main__":
    audit()
