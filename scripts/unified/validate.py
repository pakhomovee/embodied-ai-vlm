"""Cross-view metrics independent of the simulator's free object trajectories."""

import csv
import json

import cv2
import numpy as np

from scripts.geometry_fit import cfg
from scripts.paired_arm.common import ROOT, TASKS, recorded, sides
from scripts.verify_ta_sim import angle_at

from .fit import OUT, angles, load, m, r, vertices

PROFILES = ["wrist_fit", "mount_fit", "unified"]


def stat(x):
    v = np.array(x, float)
    v = v[np.isfinite(v)]
    return (
        [len(v), *np.round(np.percentile(v, [50, 90, 100]), 4).tolist()]
        if len(v)
        else [0]
    )


def rays(uv, P, R, f, k, height):
    d = (uv - [320, 240]) / f
    xy = d
    for _ in range(8):
        xy = d / (1 + k * (xy**2).sum(-1, keepdims=True))
    a = np.concatenate([xy, np.ones_like(xy[..., :1])], -1) @ R.transpose(0, 2, 1)
    return P[:, None] + a * ((height - P[:, None, 2:]) / np.minimum(-1e-5, a[:, :, 2:]))


def world(t, s, a, profile, dt):
    c = r.cfg(t, profile)["arm"]["ta"][s]
    q = angles(t, s, a, dt)
    p, A = m.w.fk(q, s, c)
    o, R, f = m.g.optics(r.unpack(c), s)
    return p + A @ o, A @ R, f, c["wrist_k1"]


def cross(t, s, a, profile, dt):
    p, A, f, k = world(t, s, a, profile, dt)

    def project(x):
        d = (x - p[:, None]) @ A
        return m.w.optics_projection(
            d[:, :, :2] / np.maximum(d[:, :, 2:], 10), k
        ) * f + [320, 240]

    pred = (project(vertices(a)) @ r.DIR).max(1)
    diff = pred - a[:, 15:31]
    outline = abs(np.where(a[:, 31:47], diff, np.minimum(diff, 0))).mean(1)
    good = a[:, 31:47].all(1)
    # Fit XY and yaw from the wrist alone on a fixed support plane.
    d = a[:, 15:31] - np.array([320, 240]) @ r.DIR
    # Backproject the intersections of adjacent support lines, then undistort.
    M = np.stack([r.DIR.T, np.roll(r.DIR.T, -1, 0)], 1)
    poly = np.einsum(
        "kij,nkj->nki", np.linalg.inv(M), np.stack([d, np.roll(d, -1, 1)], -1)
    )
    u = poly / f
    v = u
    for _ in range(8):
        v = u / (1 + k * (v * v).sum(-1, keepdims=True))
    obs = (p, A, f, (v * f @ r.DIR).max(1))
    estimate, _, _ = r.planar(obs, 30, np.full(len(a), 15))
    xy = np.linalg.norm(estimate - a[:, 3:6], axis=1)
    xy[~good] = np.nan
    return outline, xy


def tape(t, s, first):
    a = np.load(OUT / f"lines-{t}-{first}-{s}.npy").astype(float)
    a = a[a[:, 0] % 5 == 3]
    if not len(a):
        return {}
    edges = np.load(OUT / f"tape-{t}-{first}.npz")["edges"]
    dist = cv2.distanceTransform(1 - edges, cv2.DIST_L2, 5)
    pts = np.linspace(a[:, 2:4], a[:, 4:], 7, axis=1)
    result = {}
    for profile in PROFILES:
        q = rays(pts, *world(t, s, a, profile, 0), 0)
        e = cv2.remap(
            dist,
            q[:, :, :2].astype("f"),
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=100,
        )
        result[profile] = e.mean(1)
    keep = np.minimum.reduce(list(result.values())) < 12
    return {
        "candidates": len(a),
        "matched": int(sum(keep)),
        "distance_mm": {k: stat(v[keep]) for k, v in result.items()},
    }


def fingers(t, s, profile):
    with open(ROOT / "experiments/records/ta-wrist-landmarks.csv") as file:
        labels = [
            v
            for v in csv.DictReader(file)
            if v["side"] == s and v["task"] == t and v["split"] == "test"
        ]
    if not labels:
        return {}
    c = r.cfg(t, profile)["arm"]["ta"][s]

    def proj(pts):
        return m.projection(pts, *m.g.optics(r.unpack(c), s), c["wrist_k1"])

    g = m.g
    u = proj(g.FIX[g.FIX[:, 2] < -94])
    fixed = u[(u[:, 0] - u[:, 1]).argmax()]
    pairs = []
    for row in labels:
        q = recorded(t, int(row["episode"]), s)[int(row["frame"]), 5]
        angle = angle_at(cfg(t, False).arm, s, q)
        A = g.PIV[:3, :3] @ cv2.Rodrigues(np.array([0.0, 0.0, angle]))[0]
        v = proj(g.MOV[g.MOV[:, 1] < -73] @ A.T + g.PIV[:3, 3])
        moving = v[v.sum(1).argmin()]
        truth = np.array(
            [row[k] for k in ["fixed_x", "fixed_y", "moving_x", "moving_y"]], float
        ).reshape(2, 2)
        pairs.append(np.linalg.norm(np.array([fixed, moving]) - truth, axis=1))
    return {"fixed": stat(np.array(pairs)[:, 0]), "moving": stat(np.array(pairs)[:, 1])}


def main():
    report = {}
    for t in TASKS:
        for s in sides(t):
            a = load(t, s)
            test = a[a[:, 0] % 5 == 3]
            out = report[t + "-" + s] = {
                "anchors": len(a),
                "episodes": len(np.unique(a[:, 0])),
                "tape": [tape(t, s, i) for i in ([0, 49] if t == "sort" else [0])],
            }
            for profile in PROFILES:
                d = out[profile] = {"timing": {}, "fingers": fingers(t, s, profile)}
                for lag in [-1, -0.5, 0, 0.5, 1]:
                    err, xy = cross(t, s, test, profile, lag)
                    d["timing"][str(lag)] = {"outline": stat(err), "xy": stat(xy)}
            print(t, s, out["unified"], flush=True)
    (OUT / "validation.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
