"""Offline-only angle hypotheses. No commands or simulated drives are changed."""

import json
from functools import lru_cache

import cv2
import numpy as np

from scripts.geometry_samples import events
from scripts.lift_reset_path import jaws
from scripts.paired_arm.common import recorded, replay, sides
from scripts.phase4.tables import save
from scripts.unified.contact import mesh
from scripts.unified.validate import cfg, m, r, stat
from so101.actuator.ta import jaw_range

from .extract import OUT, TASKS, read, rows


def moving(x, a):
    _, _, T, axis, _ = jaws()
    return x @ (T[:3, :3] @ cv2.Rodrigues(axis * np.deg2rad(a))[0]).T + T[:3, 3]


@lru_cache(None)
def lut(t, s):
    c = r.cfg(t, "wrist_fit")["arm"]["ta"][s]

    def proj(v):
        return m.projection(v, *m.g.optics(r.unpack(c), s), c["wrist_k1"])

    v = proj(m.g.FIX[m.g.FIX[:, 2] < -94])
    fixed = v[(v[:, 0] - v[:, 1]).argmax()]
    points = m.g.MOV[m.g.MOV[:, 1] < -73]

    def tip(a):
        u = proj(moving(points, a))
        return u[u.sum(1).argmin()]

    angles = np.arange(-10, 51, 0.1)
    return fixed, angles, np.array([tip(a) for a in angles])


def section(tri, z):
    x = tri.reshape(-1, 3, 3)
    y = np.roll(x, -1, axis=1)
    mask = (x[:, :, 2] <= z) != (y[:, :, 2] <= z)
    a = x[mask]
    b = y[mask]
    return a[:, 0] + (z - a[:, 2]) * (b[:, 0] - a[:, 0]) / (b[:, 2] - a[:, 2])


@lru_cache(None)
def gap_table():
    fixed = mesh("gripper_link")
    mob = mesh("moving_jaw_so101_v1_link")
    mob = mob[mob[:, :, 1].min(1) < -40]
    levels = np.arange(-102, -68, 2)
    f = np.array([max(section(fixed, z)) for z in levels])

    def gaps(angle):
        p = moving(mob, angle)
        d = np.array([min(section(p, z), default=np.nan) for z in levels]) - f
        return [np.nanmin(d) if np.isfinite(d).any() else np.nan, d[2], d[6], d[13]]

    a = np.arange(-10, 100.26, 0.25)
    return a, np.array([gaps(i) for i in a])


def baseline(t, s):
    lo, hi, bounds = jaw_range(cfg(t, False).arm, s, *jaws()[-1])
    return np.rad2deg(lo), np.rad2deg(hi - lo) / 100, bounds


def design(q, velocity):
    return np.c_[
        np.ones(len(q)),
        (q - 25) / 10,
        np.clip(velocity, -1, 1),
        np.maximum(q - 26, 0) / 10,
    ]


def run(t, s):
    view = s + "_wrist" if t == "sort" else "wrist"
    offset = r.timing(t)[view]
    lo, k, bounds = baseline(t, s)
    fixed, angles, pix = lut(t, s)
    ev = events()
    log = []
    labels = []
    obs = []
    deltas = np.round(np.arange(-3, 3.01, 0.1), 1)
    held = [
        int(v["episode"])
        for v in rows("ta-wrist-landmarks.csv")
        if v["task"] == t and v["side"] == s and v["split"] == "test"
    ]
    raw = replay.archive(t)
    for e in range(50 if t == "lift" else 100):
        q = recorded(t, e, s)[:, 5]
        request = np.stack(raw["action"][raw["episode_index"] == e])[
            :, 5 if s == "left" else -1
        ]
        a = np.load(OUT / f"edge/{t}-{s}-{e}.npz")["edge"]
        b = np.load(OUT / f"cache/{t}-{s}-{e}.npz")["jaw"]
        start = ev.get((t, e, s), (0,))[0]
        rep = np.array([x[0] for x in read(t, e, view)])
        speed = np.gradient(q)
        ix = np.arange(len(q))
        shift = np.stack([r.shift(q, d) for d in deltas], 1)
        reliable = (
            (a[:, 5] > 24)
            & (a[:, 7] > 0.7)
            & (abs(a[:, 4] - b[:, 4]) < 12)
            & (b[:, 6] > 0.65)
            & ~rep
        )
        use = (
            reliable
            & (ix < start - 3)
            & (q < (32 if s == "left" else 36))
            & (a[:, 4] > 238)
        )
        group = np.c_[np.full(len(q), e), ix, speed, a[:, 4], b[:, 5], shift]
        obs.extend(group[use])
        for v in rows("ta-wrist-landmarks.csv"):
            if (v["task"], v["side"], int(v["episode"])) != (t, s, e):
                continue
            i = int(v["frame"])
            if rep[i]:
                continue
            labels.append(
                (
                    v["split"],
                    i,
                    e,
                    float(v["fixed_x"]),
                    float(v["fixed_y"]),
                    np.r_[
                        e,
                        i,
                        speed[i],
                        float(v["moving_x"]),
                        float(v["moving_y"]),
                        shift[i],
                    ],
                )
            )
        log.append(
            {
                "task": ix * 0 + TASKS.index(t),
                "left": ix * 0 + int(s == "left"),
                "episode": ix * 0 + e,
                "frame": ix,
                "time_s": ix / 30,
                "reading": q,
                "request": request,
                "angle_deg": lo + k * np.clip(q, *bounds),
                "clipped": (q < bounds[0]) | (q > bounds[1]),
                "speed": speed,
                "repeated": rep,
                "edge": a,
                "patch": b,
                "consensus": reliable,
                "fit_eligible": use,
            }
        )
    obs = np.array(obs).reshape(-1, 66)
    test = np.array([v[-1] for v in labels if v[0] == "test"])
    train = obs[~np.isin(obs[:, 0] % 5, [1, 3]) & ~np.isin(obs[:, 0], held)]
    result = {
        "n": sum(len(d["reading"]) for d in log),
        "bounds": bounds,
        "clipped": int(sum(d["clipped"].sum() for d in log)),
        "consensus": int(sum(d["consensus"].sum() for d in log)),
        "fit": len(train),
        "fixed": stat(
            [np.linalg.norm(fixed - v[3:5]) for v in labels if v[0] == "test"]
        ),
        "sweep": [],
    }

    def predict(data, i, z):
        q = data[:, 5 + i]
        a = np.clip(lo + k * q + design(q, data[:, 2]) @ z, -10, 100)
        return np.stack([np.interp(a, angles, col) for col in pix.T], 1)

    def score(data, i, z):
        return stat(np.linalg.norm(predict(data, i, z) - data[:, 3:5], axis=1))

    for i, d in enumerate(deltas):
        result["sweep"].append(score(train, i, np.zeros(4)))
    inferred = angles[np.argmin(((train[:, None, 3:5] - pix) ** 2).sum(2), axis=1)]
    candidates = {}
    for name, n in [
        ("raw", 0),
        ("timed", 0),
        ("lag", 0),
        ("zero", 1),
        ("scale", 2),
        ("direction", 3),
        ("hinge", 4),
    ]:
        best = np.inf
        for i, d in enumerate(deltas):
            if (
                name in ["raw", "timed"]
                and abs(d - (0 if name == "raw" else offset)) > 0.01
            ):
                continue
            z = np.zeros(4)
            if n:
                q = train[:, 5 + i]
                H = design(q, train[:, 2])[:, :n]
                y = inferred - lo - k * q
                for _ in range(8):
                    weight = 1 / np.hypot(1, (H @ z[:n] - y) / 0.5)
                    z[:n] = np.clip(
                        np.linalg.solve(
                            H.T @ (H * weight[:, None]) + np.eye(n) * 0.5,
                            H.T @ (weight * y),
                        ),
                        [-2, -0.8, -0.4, -0.6][:n],
                        [2, 0.8, 0.4, 0.6][:n],
                    )
            err = np.linalg.norm(predict(train, i, z) - train[:, 3:5], axis=1)
            val = np.mean(np.log1p((err / 8) ** 2)) + 0.01 * (d - offset) ** 2
            if val < best:
                best = val
                candidates[name] = {
                    "lag": float(d),
                    "parameters": z.tolist(),
                    "train": score(train, i, z),
                    "validation": score(obs[obs[:, 0] % 5 == 1], i, z),
                    "reserved": score(obs[obs[:, 0] % 5 == 3], i, z),
                    "manual": score(test, i, z),
                }
    result["models"] = candidates
    result["fit_episodes"] = len(np.unique(train[:, 0]))
    result["fit_reading"] = stat(train[:, 35])
    result["below_floor"] = stat(
        np.concatenate(
            [bounds[0] - d["reading"][d["reading"] < bounds[0]] for d in log]
        )
    )
    # A translated physical pivot moves the tip by (I-R) delta in link coordinates.
    _, _, T, axis, _ = jaws()
    c = r.cfg(t, "wrist_fit")["arm"]["ta"][s]
    points = m.g.MOV[m.g.MOV[:, 1] < -73]

    def tip(a, delta):
        R = T[:3, :3] @ cv2.Rodrigues(axis * np.deg2rad(a))[0] @ T[:3, :3].T
        x = moving(points, a) + (np.eye(3) - R) @ delta
        u = m.projection(x, *m.g.optics(r.unpack(c), s), c["wrist_k1"])
        return u[u.sum(1).argmin()]

    # Only use a local linearization for the pivot screen.
    grid = angles[::10]
    basis = np.stack(
        [[tip(a, d) - tip(a, np.zeros(3)) for d in np.eye(3)] for a in grid]
    )

    def pivot(data):
        i = round(30 + offset * 10)
        a = np.clip(lo + k * data[:, 5 + i], -10, 50)
        J = np.stack(
            [np.interp(a, grid, col) for col in basis.reshape(len(grid), 6).T], 1
        ).reshape(-1, 3, 2)
        return predict(data, i, np.zeros(4)) - data[:, 3:5], J.transpose(0, 2, 1)

    y, J = pivot(train)
    H = J.reshape(-1, 3)
    delta = np.clip(np.linalg.solve(H.T @ H + 10 * np.eye(3), -H.T @ y.ravel()), -1, 1)

    def pivot_score(data):
        y, J = pivot(data)
        return stat(np.linalg.norm(y + J @ delta, axis=1))

    candidates["pivot"] = {
        "parameters": delta.tolist(),
        "lag": offset,
        "train": pivot_score(train),
        "validation": pivot_score(obs[obs[:, 0] % 5 == 1]),
        "reserved": pivot_score(obs[obs[:, 0] % 5 == 3]),
        "manual": pivot_score(test),
    }
    if s == "right":
        np.savez(
            OUT / f"transfer-{t}.npz",
            train=train,
            test=test,
            angles=angles,
            pix=pix,
            lo=lo,
            k=k,
        )

    q = np.arange(0, 100.001, 0.25)
    angle = lo + k * np.clip(q, *bounds)
    grid, d = gap_table()
    geometry = {
        "task": q * 0 + TASKS.index(t),
        "left": q * 0 + int(s == "left"),
        "reading": q,
        "angle_deg": angle,
        "reachable": (q >= bounds[0]) & (q <= bounds[1]),
    }
    for key, v in zip(["minimum_sampled", "tip", "grasp", "base"], d.T, strict=True):
        geometry[key + "_mm"] = np.interp(angle, grid, v, right=np.nan)
    return result, log, geometry


if __name__ == "__main__":
    report = {}
    data = []
    geo = []
    for t in TASKS:
        for s in sides(t):
            a, b, c = run(t, s)
            report[t + "-" + s] = a
            data.extend(b)
            geo.append(c)
            print(
                t,
                s,
                a["fit"],
                [(k, v["lag"], v["manual"][1]) for k, v in a["models"].items()],
                flush=True,
            )
    for t in TASKS:
        # Apply the mean of two separately fitted right-arm corrections to the excluded task.
        other = [report[u + "-right"]["models"]["direction"] for u in TASKS if u != t]
        lag = round(np.mean([x["lag"] for x in other]), 1)
        z = np.mean([x["parameters"] for x in other], 0)
        with np.load(OUT / f"transfer-{t}.npz") as raw:
            test = raw["test"]
            q = test[:, 35 + round(10 * lag)]
            a = raw["lo"] + raw["k"] * q + design(q, test[:, 2]) @ z
            uv = np.stack([np.interp(a, raw["angles"], col) for col in raw["pix"].T], 1)
            report[t + "-right"]["transfer"] = {
                "lag": lag,
                "parameters": z.tolist(),
                "manual": stat(np.linalg.norm(uv - test[:, 3:5], axis=1)),
            }
    save(OUT / "jaw_observations.parquet", data)
    save(OUT / "jaw_geometry.parquet", geo)
    (OUT / "jaw.json").write_text(json.dumps(report, indent=2, default=float))
