"""December TA folded-arm registration. All lengths mm, rotations degrees, OpenCV axes."""

import csv
import hashlib
import json
from zipfile import ZipFile

import cv2
import numpy as np

from scripts import ta_session_audit as ta
from scripts.mount_fit import fit as mount
from scripts.mount_fit.evidence import OUT, ROOT, SRC


def rot(x):
    return cv2.Rodrigues(np.deg2rad(np.array(x, float)))[0]


def relative_camera(model):
    axes = np.array(model["pcb_axes"])
    return model["pcb_center_mm"] + axes[:, 0] * model["pupil_mm"], axes @ mount.OPT


def pose(q, arm, camera, z):
    p, A = ta.c.gripper_pose(q, "right", arm)
    pos, axes = camera
    pivot = np.array([22.36485, 119, 2.40026]) + arm["root_delta_world_mm"]
    # Empirical interpolation coordinate, not an encoder correction.
    yaw = z[6] * (q[1] - q[2] + 188)
    turn = rot([0, 0, yaw])
    T = rot(z[3:6])
    return pivot + turn @ (T @ (p + A @ pos - pivot) + z[:3]), turn @ T @ A @ axes


def registered_pose(q, profile):
    """Return world camera center in mm and OpenCV axes only in the observed regime."""
    q = np.asarray(q, float)
    if (
        q.shape != (6,)
        or not np.isfinite(q).all()
        or np.any(q[:5] < profile["min_deg"])
        or np.any(q[:5] > profile["max_deg"])
    ):
        raise ValueError("Outside the December TA right-wrist calibration range")
    return pose(
        q, profile["arm"], relative_camera(profile["camera"]), profile["parameters"]
    )


def residual(sample, z, arm, camera, lens):
    q, xyz, uv = sample
    return (
        mount.projection(xyz, *pose(q, arm, camera, z), lens["focal_px"], lens["k1"])
        - uv
    )


def solve(samples, arm, camera, lens, scale):
    def fun(z):
        return np.concatenate(
            [z]
            + [residual(a, z * scale, arm, camera, lens).ravel() / 2 for a in samples]
        )

    z = np.zeros(7)
    for _ in range(10):
        y = fun(z)
        J = np.array([(fun(z + h) - y) * 1000 for h in np.eye(7) * 0.001]).T
        z -= np.linalg.solve(J.T @ J + np.eye(7) * 0.01, J.T @ y)
    return z * scale


def metrics(errors):
    lengths = [np.linalg.norm(e, axis=1) for e in errors]
    v = np.concatenate(lengths)
    return {
        "corners": len(v),
        "median_capture": float(np.median([np.median(x) for x in lengths])),
        "pooled_median_p90_max": np.percentile(v, [50, 90, 100]).tolist(),
    }


def main():
    source = OUT / "evidence.json"
    ev = json.loads(source.read_text())
    names = ev["representatives"]
    grids = {k: tuple(map(np.array, v)) for k, v in ev["grids"].items()}
    assert len(grids) == 13 and len(names) == 5
    lens = ev["lens"]
    model = mount.cfg("sort", "mount_fit")["arm"]["ta"]["right"]
    camera = relative_camera(model)
    arm = ta.c.wrist_model("sort", "right", np.zeros(11))
    arm = {k: arm[k] for k in ["joint_delta_deg", "root_delta_world_mm"]}
    data = mount.prepare(
        {(t, s): mount.w.load(t, s) for t in mount.TASKS for s in mount.sides(t)}
    )
    depth = model["barrel_mm"] - 2.1
    scales = {
        "translation": [10] * 3 + [0] * 4,
        "rigid": [10] * 3 + [4] * 3 + [0],
        "fold": [10] * 3 + [4] * 3 + [0.2],
    }
    params = {
        n: solve([grids[k] for k in names], arm, camera, lens, v)
        for n, v in scales.items()
    }
    q = np.array([a[0][:5] for a in grids.values()])
    profile = {
        "parameters": params["fold"].tolist(),
        "arm": arm,
        "camera": model,
        "lens": lens,
        "min_deg": q.min(0).tolist(),
        "max_deg": q.max(0).tolist(),
        "session": "20261217-right-only",
        "evidence_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }
    errors = {}
    for k, s in grids.items():
        errors[k] = {
            n: residual(s, v, arm, camera, lens)
            for n, v in {**params, "before": np.zeros(7)}.items()
        }
        errors[k]["demo_offsets"] = residual(s, np.zeros(7), model, camera, lens)
    folds = []
    for group in [names[:2], names[2:3], names[3:]]:
        train = [k for k in names if k not in group]
        samples = [grids[k] for k in train]
        L = ta.fit_lens(samples)
        # Rebuild the previous selected optical family using only retained TA poses.
        z = mount.solve(data, mount.checker(ev, train), L, depth, 1, 2, 120)
        _, center, axes = mount.model(z, "right", L, depth)
        C = (center + axes[:, 0] * (depth + z[12]), axes @ mount.OPT)
        fitted = {n: solve(samples, arm, C, L, v) for n, v in scales.items()}
        folds.append(
            {
                "train": train,
                "test": group,
                "lens": L,
                "params": {n: v.tolist() for n, v in fitted.items()},
            }
        )
        for k in group:
            for n, v in {**fitted, "before": np.zeros(7)}.items():
                errors[k]["held_" + n] = residual(grids[k], v, arm, C, L)
    captures = {}
    panels = []
    with ZipFile(SRC / "ta-session-20261217.zip") as archive:
        folders = {
            r["local_time"][11:19]: r["folder"]
            for r in csv.DictReader(archive.read("captures.csv").decode().splitlines())
        }
        for k, values in errors.items():
            captures[k] = {n: metrics([v])["median_capture"] for n, v in values.items()}
            if k not in names:
                continue
            ta.image(archive, folders[k], "right_wrist")
            panels.append(
                {
                    "time": k,
                    "observed": grids[k][2].tolist(),
                    "predictions": {
                        n: (grids[k][2] + v).tolist() for n, v in values.items()
                    },
                    "scores": captures[k],
                }
            )
            (OUT / (k.replace(":", "") + ".png")).write_bytes(
                archive.read(folders[k] + "/right_wrist.png")
            )
    summary = {n: metrics([errors[k][n] for k in names]) for n in errors[names[0]]}
    full = {
        n: metrics([v[n] for v in errors.values()])
        for n in ["before", "fold", "demo_offsets"]
    }
    report = {
        "summary": summary,
        "all_captures": full,
        "folds": folds,
        "captures": captures,
        "profile": profile,
    }
    (ROOT / "experiments/records/right-checker.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    (OUT / "right.html").write_text(
        (ROOT / "scripts/mount_fit/right.html")
        .read_text()
        .replace("/*DATA*/", json.dumps(panels))
    )
    for n, v in summary.items():
        print(n, round(v["median_capture"], 2), np.round(v["pooled_median_p90_max"], 2))
    print(full)


if __name__ == "__main__":
    main()
