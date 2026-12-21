"""Re-estimate reserved sequences without a camera and evaluate in native pixels."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.geometry_fit import pixels
from scripts.phase4.reconstruct import (
    DATA,
    DIR,
    OUT,
    PROFILE,
    VERTICES,
    angle,
    cameras,
    matrix,
    observation,
    predict,
    read,
    replay,
    rot,
    shift,
    solve,
    timing,
)

DEST = OUT / "validation_v2"


def native(p, R, cam, raw, role, size, delay, *, center=(320, 240)):
    view, P, A, f, lens = cam
    ok = np.array([not r[0] and r[1 if role == "red" else 2] is not None for r in raw])
    xyz = VERTICES * (size / 30) @ R.transpose(0, 2, 1) + shift(p, delay)[:, None]
    if view == "front":
        old, _delta = lens
        rays = xyz - P[:, None]
        xyz = P[:, None] + rays * ((15 - P[:, None, 2:]) / rays[:, :, 2:])
        uv = pixels(xyz, old)
    else:
        d = (xyz - P[:, None]) @ A
        ray = d[:, :, :2] / np.maximum(d[:, :, 2:], 10)
        uv = ray * f * (1 + lens * np.minimum((ray**2).sum(2, keepdims=True), 0.25)) + center
    pred = (uv @ DIR).max(1)
    result = np.full(len(p), np.nan)
    for i in np.flatnonzero(ok):
        a = raw[i][1 if role == "red" else 2]
        if a[0] < (360 if view == "front" else 1800):
            continue
        hull = np.array(a[2])
        if len(hull) < 3:
            continue
        h = hull @ DIR
        corners = hull[h.argmax(0)]
        visible = ((corners > 2) & (corners < [637, 477])).all(1)
        diff = pred[i] - h.max(0)
        if visible.sum() >= 3:
            result[i] = abs(np.where(visible, diff, np.minimum(0, diff))).mean()
    return result


def run(key):
    task, ep = key
    dest = DEST / f"{task}-{ep}.npz"
    if (
        dest.exists()
        and dest.stat().st_mtime >= (DATA / f"{task}-{ep}.npz").stat().st_mtime
    ):
        return
    cams, _arms = cameras(task, ep)
    raw = [read(task, ep, c[0]) for c in cams]
    out = {}
    for role in ["red"] if task == "lift" else ["red", "green"]:
        nominal = np.load(DATA / f"{task}-{ep}.npz")[role]
        orig = nominal[:, :3] * 1000
        base = [observation(c, a, role) for c, a in zip(cams, raw, strict=True)]
        for label in [
            "base",
            "3a",
            "28",
            "29",
            "31",
            "32",
            "t-1",
            "t-0.5",
            "t0.5",
            "t1",
        ] + ["omit" + str(i) for i in range(len(cams))]:
            delta = float(label[1:]) if label.startswith("t") else 0
            views, links = cameras(
                task, ep, "demo_motion" if label == "3a" else "wrist_fit", delta
            )
            obs = (
                base
                if not delta and label != "3a"
                else [observation(c, a, role) for c, a in zip(views, raw, strict=True)]
            )
            size = int(label) if label.isdigit() else 30
            omit = int(label[-1]) if label.startswith("omit") else -1
            if label == "base":
                p, R = orig, matrix(nominal[:, 3:7])
            else:
                p, R, _q, _, _ = solve(
                    obs,
                    links,
                    size,
                    task == "stack",
                    omit,
                    timing(task)["front"] + delta,
                )
            err = []
            for j, c in enumerate(views):
                dt = timing(task)[c[0]] + delta
                val = native(p, R, c, raw[j], role, size, dt)
                if omit >= 0:
                    # Test the withheld image only when another camera provided fresh evidence.
                    seen = np.any(
                        [
                            (~o[6]) & (o[5] > (360 if i == 0 else 1800))
                            for i, o in enumerate(obs)
                            if i != omit
                        ],
                        0,
                    )
                    val[~seen] = np.nan
                err.append(val)
            out[role + "_" + label] = np.c_[
                np.linalg.norm(p - orig, axis=1), *err
            ].astype("float32")
    tmp = dest.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(dest)
    print(key, flush=True)


def synthetic():
    # Matched rays, independent samples with continuous tabletop yaw and translations.
    rng = np.random.default_rng(42)
    xyz = np.column_stack(
        [rng.uniform(190, 340, 500), rng.uniform(100, 480, 500), np.full(500, 15.0)]
    )
    R = rot(np.c_[np.zeros((500, 2)), rng.uniform(0, np.pi / 2, 500)])
    P = np.tile([260, 300, 460.0], (500, 1))
    A = np.tile(np.diag([1.0, -1.0, -1.0]), (500, 1, 1))
    cam = P, A, 570.0
    true = predict(xyz, R, cam, 30)

    def obs(area):
        return (
            *cam,
            true,
            np.ones_like(true, bool),
            np.full(500, area),
            np.zeros(500, bool),
        )

    # Independent static positions are evaluated as short constant clips.
    from scripts.phase4.reconstruct import planar

    est, U, _ = planar(obs(1800), 30, np.full(500, 15))
    return {
        "samples": len(xyz),
        "planar_mm": np.percentile(
            np.linalg.norm(est - xyz, axis=1), [50, 90, 100]
        ).tolist(),
        "yaw_deg": np.percentile(
            np.rad2deg(angle(U.transpose(0, 2, 1) @ R)), [50, 90, 100]
        ).tolist(),
    }


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    (OUT / "synthetic.json").write_text(json.dumps(synthetic()))
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(run, [k for k in replay.cases(PROFILE) if k[1] % 5 == 3]))
