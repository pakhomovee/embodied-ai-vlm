"""Small bounded perturbations trained on tape only. Cube outlines are external checks."""

import json

import cv2
import duckdb
import numpy as np

from scripts.geometry_fit import c, fk
from scripts.phase4.tables import save
from scripts.unified.validate import angles, load, m, r, rays, stat, vertices

from .extract import OUT, TASKS

LIMIT = np.repeat(
    [1.0, 1.0, 2.0, 0.005, 1.0, 1.0, 0.5, 0.75, 0.4], [3, 3, 5, 5, 10, 15, 5, 5, 5]
)
MODELS = {
    "baseline": [],
    "mount": range(6),
    "zeros": range(6, 11),
    "span": range(11, 16),
    "tilt": range(16, 26),
    "origin": range(26, 41),
    "length": range(41, 46),
    "reach": range(46, 51),
    "direction": range(51, 56),
    "joint": range(6, 56),
    "combined": range(56),
}


def rot(x):
    return cv2.Rodrigues(np.deg2rad(x))[0]


def transform(q, v, s, cal, z):
    p = np.tile(
        np.array([22.36485, 119 if s == "right" else 481, 2.40026])
        + cal["root_delta_world_mm"],
        (len(q), 1),
    )
    R = np.tile(np.eye(3), (len(q), 1, 1))
    reach = (fk(q, s, cal)[0][:, 0:1] - 200) / 150
    a = (
        q[:, :5] * (1 + z[11:16])
        + cal["joint_delta_deg"]
        + z[6:11]
        + z[46:51] * reach
        + z[51:] * np.clip(v[:, :5], -1, 1)
    )
    for i, ((x, B), theta) in enumerate(zip(c.BASES, np.deg2rad(a).T, strict=True)):
        p += R @ (
            np.array(x)
            + z[26 + 3 * i : 29 + 3 * i]
            + z[41 + i] * np.array(x) / max(np.linalg.norm(x), 1)
        )
        tilt = rot(np.r_[z[16 + 2 * i : 18 + 2 * i], 0.0])
        D = np.zeros_like(R)
        D[:, 0, 0] = D[:, 1, 1] = np.cos(theta)
        D[:, 0, 1] = -np.sin(theta)
        D[:, 1, 0] = np.sin(theta)
        D[:, 2, 2] = 1
        R = R @ B @ tilt @ D @ tilt.T
    return p, R


def observation(t, s, a, strip):
    q = angles(t, s, a)
    v = (angles(t, s, a, 1) - angles(t, s, a, -1)) / 2
    cal = r.cfg(t, "wrist_fit")["arm"]["ta"][s]
    o, B, f = m.g.optics(r.unpack(cal), s)
    k = cal["wrist_k1"]
    p, R = transform(q, v, s, cal, LIMIT * 0)
    for u, w in zip((p, R), fk(q, s, cal), strict=True):
        np.testing.assert_allclose(u, w, atol=1e-8)

    def residual(beta):
        z = LIMIT * beta
        p, R = transform(q, v, s, cal, z)
        C = p + R @ (o + z[:3])
        A = R @ B @ rot(z[3:6])
        if strip:
            u = rays(((a[:, 2:4] + a[:, 4:6]) / 2)[:, None], C, A, f, k, 0)
            return u[np.arange(len(q)), 0, a[:, 6].astype(int)] - a[:, 7]
        d = (vertices(a) - C[:, None]) @ A
        uv = m.w.optics_projection(d[:, :, :2] / np.maximum(d[:, :, 2:], 10), k) * f + [
            320,
            240,
        ]
        diff = (uv @ r.DIR).max(1) - a[:, 15:31]
        return abs(np.where(a[:, 31:47], diff, np.minimum(diff, 0))).mean(1)

    return residual, q, v


def fit(J, y, e):
    if not J.shape[1]:
        return np.zeros(0)
    w = (
        1
        / np.unique(e, return_inverse=True, return_counts=True)[2][
            np.unique(e, return_inverse=True)[1]
        ]
    )
    z = np.zeros(J.shape[1])
    for _ in range(10):
        weight = w / np.hypot(1, (J @ z + y) / 3)
        z = np.clip(
            np.linalg.solve(
                J.T @ (J * weight[:, None]) + np.eye(len(z)) * 8, -J.T @ (y * weight)
            ),
            -1,
            1,
        )
    return z


def main():
    report = {}
    out = []
    metrics = []
    for side in ["left", "right"]:
        data = []
        X = []
        Y = []
        E = []
        for t in ["sort"] if side == "left" else TASKS:
            tid = TASKS.index(t)
            raw = duckdb.sql(
                f"""select episode,frame,segment_0,segment_1,segment_2,segment_3,axis,target_mm,wrist_fit from '{OUT}/tape_observations.parquet' where task={tid} and "left"={int(side == "left")}"""
            ).fetchnumpy()
            for strip, a in [
                (True, np.stack(list(raw.values()), 1).astype(float)),
                (False, load(t, side)),
            ]:
                fun, q, v = observation(t, side, a, strip)
                y = fun(LIMIT * 0)
                data.append(
                    (
                        t,
                        strip,
                        a,
                        fun,
                        {
                            "task": a[:, 0] * 0 + tid,
                            "left": a[:, 0] * 0 + int(side == "left"),
                            "episode": a[:, 0],
                            "frame": a[:, 1],
                            "tape": a[:, 0] * 0 + int(strip),
                            "q": q,
                            "velocity": v,
                        },
                    )
                )
                if not strip:
                    continue
                np.testing.assert_allclose(y, a[:, 8], atol=0.002)
                mask = ~np.isin(a[:, 0] % 5, [1, 3])
                X.append(
                    np.stack(
                        [
                            (fun(z * 0.01)[mask] - y[mask]) * 100
                            for z in np.eye(len(LIMIT))
                        ],
                        1,
                    )
                )
                Y.extend(y[mask])
                E.extend(a[mask, 0] + tid * 100)
        J = np.vstack(X)
        e = np.array(E)
        y = np.array(Y)
        report[side] = {"svd": np.linalg.svd(J, compute_uv=False).tolist()}
        for name, ids in MODELS.items():
            b = np.zeros_like(LIMIT)
            b[ids] = fit(J[:, ids], y, e)
            entry = {"parameters": (LIMIT * b).tolist()}
            report[side][name] = entry
            for t, strip, a, fun, table in data:
                val = fun(b)
                table[name] = val
                for start in [0, 49] if t == "sort" else [0]:
                    for split in [1, 3]:
                        mask = (a[:, 0] % 5 == split) & (
                            (a[:, 0] >= 49) == bool(start) if t == "sort" else True
                        )
                        key = f"{t}-{start}-{split}-" + ("tape" if strip else "cube")
                        entry[key] = stat(abs(val[mask]))
            print(
                side, name, entry["sort-0-3-tape"], entry["sort-49-3-tape"], flush=True
            )
        for t, strip, a, fun, table in data:
            out.append(table)
            for i in np.unique(a[:, 0]):
                msk = a[:, 0] == i
                metrics.append(
                    {
                        k: np.array([np.median(abs(x[msk]))])
                        for k, x in table.items()
                        if k not in ("q", "velocity", "frame")
                    }
                )
    save(OUT / "kinematic_residuals.parquet", out)
    save(OUT / "calibration_metrics.parquet", metrics)
    (OUT / "mechanics.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
