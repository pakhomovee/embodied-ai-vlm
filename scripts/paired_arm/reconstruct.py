"""Conservative jaw contour censoring and camera-blind validation."""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np

from scripts.phase4 import reconstruct as r
from scripts.phase4.benchmark import LABEL
from scripts.phase4.synthetic import exercise
from scripts.phase4.validate import native

from .common import OUT, PROFILE, TICKS, replay

profile = "paired_arm" if "--paired" in sys.argv else "wrist_fit"
suffix = "-paired" if profile == "paired_arm" else ""
if "--mount-fit" in sys.argv:
    profile, suffix = "mount_fit", "-mount"
if "--unified-calibration" in sys.argv:
    profile,suffix="unified","-unified"
dest = OUT / ("recon" + suffix)


def base(t, s):
    return r.cfg(t, profile)["arm"]["ta"][s]


def center(t, s):
    return np.array([320, 240]) + base(t, s).get("wrist_center_shift_px", [0, 0])


@lru_cache(1024)
def fingers(t, s, angle):
    g = r.g
    x = r.unpack(base(t, s))
    p, R, f = g.optics(x, s)
    A = g.PIV[:3, :3] @ cv2.Rodrigues(np.array([0.0, 0.0, np.deg2rad(angle)]))[0]
    polygons = []
    for points in [g.FIX, g.MOV @ A.T + g.PIV[:3, 3]]:
        xyz = (points - p) @ R
        v = xyz[xyz[:, 2] > 12]
        u = v[:, :2] / v[:, 2:]
        uv = u * f * (
            1 + base(t, s)["wrist_k1"] * np.minimum(0.25, (u * u).sum(1, keepdims=True))
        ) + center(t, s)
        polygons.append(cv2.convexHull(uv.astype("f")))
    return polygons


def observe(t, cam, features, role, s, angles, span):
    a = r.observation(cam, features, role, center=center(t, s) if s else (320, 240))
    occluded = np.zeros(len(features), int)
    for i in np.flatnonzero(a[6]):
        a[5][i] = 0
        a[4][i] = False
    if s:
        degrees = np.rad2deg(
            span[0] + (span[1] - span[0]) * r.shift(angles, r.timing(t)[cam[0]]) / 100
        )
        for i in np.flatnonzero(a[5] > 1800):
            hull = np.array(features[i][1 if role == "red" else 2][2], float)
            pts = hull[(hull @ r.DIR).argmax(0)]
            mask = np.zeros(16, bool)
            for poly in fingers(t, s, round(float(np.clip(degrees[i], -10, 100)))):
                mask |= np.array(
                    [cv2.pointPolygonTest(poly, tuple(pt), True) > -5 for pt in pts]
                )
            occluded[i] = (a[4][i] & mask).sum()
            a[4][i, mask] = False
    return a, occluded


def blind(obs, j):
    return [
        a
        if i != j
        else (
            *a[:3],
            np.zeros_like(a[3]),
            np.zeros_like(a[4]),
            np.zeros_like(a[5]),
            np.ones_like(a[6]),
        )
        for i, a in enumerate(obs)
    ]


def run(key):
    t, e = key
    target = dest / f"{t}-{e}.npz"
    if target.exists():
        return
    cams, arms = r.cameras(t, e, profile)
    with np.load(TICKS / f"{t}-{e}-3b-base.npz") as data:
        m = json.loads(str(data["meta"]))
    raw = [r.read(t, e, c[0]) for c in cams]
    out = {}
    for role in m["roles"]:
        observations = []
        for i, cam in enumerate(cams):
            s = m["sides"][i - 1]
            a, occ = observe(
                t,
                cam,
                raw[i],
                role,
                s if i else None,
                arms[s][2],
                m["jaw_limits"][i - 1],
            )
            observations.append(a)
            out[role + str(i)] = occ
        for omit in range(-1, len(cams)) if e % 5 in [1, 3] else [-1]:
            inp = blind(observations, omit)
            p, R, qual, err, sig = r.solve(
                inp,
                arms,
                stack=t == "stack",
                omit=omit,
                delay=r.timing(t)["front"],
                temporal=True,
            )
            if omit < 0:
                out[role] = np.c_[
                    p / 1000, r.quat(R), qual, sig[:, 0] / 1000, sig[:, 1], err
                ]
            else:
                cam = cams[omit]
                error = native(
                    p,
                    R,
                    cam,
                    raw[omit],
                    role,
                    30,
                    r.timing(t)[cam[0]],
                    center=center(t, m["sides"][omit - 1]) if omit else (320, 240),
                )
                fresh = np.any(
                    [a[5] > (360 if i == 0 else 1800) for i, a in enumerate(inp)],
                    axis=0,
                )
                out[role + "omit" + str(omit)] = np.where(fresh, error, np.nan)
    np.savez_compressed(target, **out)


def report():
    result = {}
    for t, s, role in [
        ("lift", "right", "red"),
        ("stack", "right", "red"),
        ("stack", "right", "green"),
        ("sort", "left", "green"),
        ("sort", "right", "red"),
    ]:
        k = 2 if t == "sort" and s == "right" else 1
        data = []
        for e in range(3, 50 if t == "lift" else 100, 5):
            label = LABEL[t, e]
            with (
                np.load(r.DATA / f"{t}-{e}.npz") as old,
                np.load(dest / f"{t}-{e}.npz") as f,
            ):
                x = old[role]
                g = old[s]
                n = 3 if t == "sort" else 2
                tip = g[:, :3] + r.matrix(g[:, 3:7]) @ [0.014, 0, -0.098]
                visible = ((x[:, 10 + n] > 360) | (x[:, 10 + n + k] > 1800)) & (
                    np.linalg.norm(tip - x[:, :3], axis=1) < 0.085
                )
                end = (
                    int(label["review_frame"]) + 1
                    if int(label["pre_intervention"])
                    else len(x)
                )
                data.append(
                    np.c_[
                        visible,
                        x[:, 7] < 2,
                        f[role][:, 7] < 2,
                        f[role + "omit0"],
                        f[role + "omit" + str(k)],
                    ][:end]
                )
        d = np.vstack(data)
        entry = {
            "visible": int(d[:, 0].sum()),
            "covered": d[d[:, 0] > 0, 1:3].sum(0).tolist(),
        }
        for i, name in enumerate(["front", "wrist"]):
            v = d[:, 3 + i]
            v = v[np.isfinite(v)]
            entry[name] = (
                [len(v), *np.percentile(v, [50, 90]).tolist()] if len(v) else []
            )
        result[t + "-" + s + "-" + role] = entry
    result["synthetic"] = exercise(temporal=True)
    (OUT / ("reconstruction" + suffix + ".json")).write_text(
        json.dumps(result, indent=2)
    )


if __name__ == "__main__":
    dest.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run, replay.cases(PROFILE)))
    report()
