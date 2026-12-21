"""One physical PCB-to-optics model, frozen arm kinematics, robust demo and TA fit."""

import json

import cv2
import numpy as np
from omegaconf import OmegaConf

from scripts import ta_session_audit as ta
from scripts.geometry_fit import SQUARE, B, pixels
from scripts.paired_arm.camera import cfg, g, start, w
from scripts.paired_arm.common import ROOT, TASKS, sides

from .evidence import OUT

# Columns are sensor right, down and forward in PCB coordinates.
OPT = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


def rot(v):
    return cv2.Rodrigues(np.deg2rad(np.array(v, float)))[0]


def optics(x, s):
    return g.optics(x, s)


def projection(pts, o, R, f, k):
    ray = (pts - o) @ R
    return w.optics_projection(ray[..., :2] / np.maximum(ray[..., 2:], 10), k) * f + [
        320,
        240,
    ]


def model(z, s, lens, depth):
    # Shared 6D pose plus bounded antisymmetric assembly tolerances, no free ray origin.
    a = z[:6] + (1 if s == "left" else -1) * z[6:12]
    center = B[:3, 3] * 1000 + a[:3]
    axes = rot(a[3:]) @ B[:3, :3]
    R = axes @ OPT
    p = center + axes[:, 0] * (depth + z[12])
    f = lens["focal_px"] * (1 + (z[13] if s == "left" else 0) * 0.01)
    prior = g.ORIG[s]
    xx = np.r_[
        p - prior[:3, 3],
        np.rad2deg(cv2.Rodrigues(prior[:3, :3].T @ R)[0].ravel()),
        100 * np.log(f / g.data["focal"]),
    ]
    return xx, center, axes


def local(q, xyz, s, x):
    p, r = w.fk(q, s, w.update(x))
    return (xyz - p[:, None]) @ r


def board_data(b, x, mask, stride):
    q, cam, axes, obs, uv, ids, cams = w.subset(b, mask, stride)
    p, r = w.fk(q, b.side, w.update(x))
    return p, r, cam, axes, obs, uv, ids, cams, x[15:]


def board_err(center, A, data, native=False):
    p, r, cam, axes, obs, uv, ids, cams, delta = data
    corners = center + SQUARE @ A[:, 1:].T
    pts = corners @ r.transpose(0, 2, 1) + p[:, None]
    origin = cam + delta
    d = pts - origin[:, None]
    pts = origin[:, None] + d * ((15 - origin[:, None, 2:]) / d[:, :, 2:])
    if native:
        pred = np.zeros_like(uv, dtype=float)
        for i in np.unique(ids):
            pred[ids == i] = pixels(pts[ids == i], cams[i])
        return pred - uv
    P = (pts - cam[:, None]) @ axes
    return (P[:, :, :2] / P[:, :, 2:] - obs) * 570


def loss(r, n, scale):
    v = r.ravel() / scale
    return np.sign(v) * np.sqrt(n * np.log1p(v * v) / v.size)


def prepare(tracks):
    data = []
    starts = w.events()
    for (t, s), (a, b) in tracks.items():

        def mask(v, t=t):
            m = ~np.isin(v.ep % 5, [1, 3])
            if t == "sort":
                m &= ~np.isin(v.ep, [4, 8, 18, 26, 29, 54, 82])
            if t == "stack":
                m &= v.ep != 19
            return m

        x = start(t, s)
        clean = mask(a) & (a.t < np.array([starts[t, e, s][0] for e in a.ep]) - 4)
        q, xyz, obs, trunc = w.subset(a, clean, 4)
        data.append((s, local(q, xyz, s, x), obs, trunc, board_data(b, x, mask(b), 7)))
    return data


def checker(evidence, names):
    rows = []
    for key in names:
        q, xyz, uv = map(np.array, evidence["grids"][key])
        p, A = ta.c.gripper_pose(
            q, "right", ta.c.wrist_model("sort", "right", np.zeros(11))
        )
        points = (xyz - p) @ A
        rows.append((points, uv))
    return rows


def solve(data, checks, lens, depth, slack, focal, board_weight, fingers=120, active_sides=("right","left")):
    k = lens["k1"]
    scales = np.array(
        [1.5, 1.5, 1.5, 2.0, 2.0, 2.0, 0.65, 0.65, 0.65, 0.65, 0.65, 0.65, 1.5, 2]
    )
    bounds = np.array([3, 3, 3, 5, 5, 5] + [slack] * 6 + [min(2, depth * 0.10), focal])

    def fun(z):
        parts = [z / scales]
        for s in active_sides:
            xx, center, A = model(z, s, lens, depth)
            x = start("sort", s)
            x[8:15] = xx
            o, R, f = optics(x, s)
            parts.append(loss(w.finger(x, s, k), fingers, 5))
            for side, xyz, obs, trunc, b in data:
                if s != side:
                    continue
                diff = (projection(xyz, o, R, f, k) @ w.DIR).max(1) - obs
                parts.extend(
                    [
                        loss(
                            np.where(trunc, np.minimum(0, diff), diff),
                            420 if s == "right" else 1200,
                            12 if s == "right" else 21,
                        ),
                        loss(board_err(center, A, b), board_weight, 6),
                    ]
                )
            if s == "right":
                for pts, uv in checks:
                    err = projection(pts, o, R, f, k) - uv
                    # TA and demo table origins differ. Keep shape and weak absolute information.
                    parts.extend(
                        [loss(err - err.mean(0), 16, 4), loss(err.mean(0), 4, 60)]
                    )
        return np.concatenate(parts)

    z = np.zeros(14)
    for _ in range(18):
        y = fun(z)
        J = np.array([(fun(z + h) - y) * 100 for h in np.eye(14) * 0.01]).T
        delta = np.linalg.solve(J.T @ J + np.diag(1 + (bounds == 0) * 1e9), J.T @ y)
        trial = min(
            [np.clip(z - a * delta, -bounds, bounds) for a in [1, 0.5, 0.2, 0.05, 0]],
            key=lambda t: np.linalg.norm(fun(t)),
        )
        if np.linalg.norm(trial - z) < 0.001:
            break
        z = trial
    return z


def evaluate(t, s, pair, z, lens, depth, part):
    a, b = pair
    x = start(t, s)
    center, A = B[:3, 3] * 1000, B[:3, :3]
    k = w.K1
    if z is not None:
        x[8:15], center, A = model(z, s, lens, depth)
        k = lens["k1"]
    mask = a.ep % 5 == part
    err = abs(w.support(x, s, k, w.subset(a, mask))).mean(1)
    pcb = board_err(center, A, board_data(b, x, b.ep % 5 == part, 1), True)
    jaw = w.finger(x, s, k)
    return {
        "n": len(err),
        "outline": w.metrics(err),
        "finger": w.metrics(np.linalg.norm(jaw.reshape(-1, 2), axis=1)),
        "board": w.metrics(np.linalg.norm(pcb.mean(1), axis=1)),
    }


def score(results):
    return sum(
        (
            v["outline"][0]
            + 0.25 * v["outline"][1]
            + v["finger"][0]
            + 0.6 * v["board"][0]
        )
        / (3 if k.endswith("right") else 1)
        for k, v in results.items()
    )


def main():
    ev = json.loads((OUT / "evidence.json").read_text())
    lens = ev["lens"]
    # Combine two near duplicate left views, then take median with three right views.
    v = [p["apparent_depth_mm"] for p in ev["photos"].values()]
    barrel = float(np.median([np.mean(v[:2]), *v[2:]]))
    depth = barrel - 2.1
    tracks = {(t, s): w.load(t, s) for t in TASKS for s in sides(t)}
    data = prepare(tracks)
    checks = checker(ev, ev["representatives"])
    report = {"lens": lens, "barrel_mm": barrel, "candidates": {}}
    for name, args in [
        ("phase3b", None),
        ("shared", (0, 0, 120)),
        ("tight", (1, 0, 120)),
        ("optical", (1, 2, 120)),
        ("relaxed", (2, 5, 120)),
        ("anchor", (2, 5, 400)),
        ("tips", (1, 2, 100, 430)),
        ("tips_wide", (2, 5, 100, 430)),
        ("tips_fixed", (1, 0, 100, 430)),
    ]:
        z = solve(data, checks, lens, depth, *args) if args else None
        val = {
            t + "-" + s: evaluate(t, s, pair, z, lens, depth, 1)
            for (t, s), pair in tracks.items()
        }
        report["candidates"][name] = {
            "parameters": None if z is None else z.tolist(),
            "validation": val,
            "score": score(val),
        }
        print(
            name, round(score(val), 2), val["sort-left"], val["sort-right"], flush=True
        )
    choice = min(
        (n for n in report["candidates"] if n != "phase3b"),
        key=lambda n: report["candidates"][n]["score"],
    )
    report["selected"] = choice
    for name in ["phase3b", choice]:
        row = report["candidates"][name]
        z = np.array(row["parameters"]) if row["parameters"] else None
        row["test"] = {
            t + "-" + s: evaluate(t, s, pair, z, lens, depth, 3)
            for (t, s), pair in tracks.items()
        }
        x = start("sort", "right")
        if z is not None:
            x[8:15] = model(z, "right", lens, depth)[0]
        o, R, f = optics(x, "right")
        k = lens["k1"] if z is not None else w.K1
        row["TA"] = {}
        for key, (pts, uv) in zip(ev["grids"], checker(ev, ev["grids"]), strict=True):
            err = projection(pts, o, R, f, k) - uv
            row["TA"][key] = {
                "median": float(np.median(np.linalg.norm(err, axis=1))),
                "pose_refit_rms": ta.rms_by_pose(
                    tuple(map(np.array, ev["grids"][key])), f, k
                ),
            }
    for t in TASKS:
        c = cfg(t, "wrist_fit").copy()
        c["arm"] = {"ta": {}}
        for s in sides(t):
            x = start(t, s)
            x[8:15], p, A = model(z, s, lens, depth)
            c["arm"]["ta"][s] = {
                **w.update(x),
                "wrist_k1": lens["k1"],
                "pcb_center_mm": p.tolist(),
                "pcb_axes": A.tolist(),
                "barrel_mm": barrel,
                "pupil_mm": float(depth + z[12]),
            }
        (ROOT / f"configs/mount_fit/{t}.yaml").write_text(
            "# Experimental rigid wrist calibration.\n" + OmegaConf.to_yaml(c)
        )
    (OUT / "fit.json").write_text(json.dumps(report, indent=2))
    print(choice, z)


if __name__ == "__main__":
    main()
