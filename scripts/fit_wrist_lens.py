"""Phase 3b. Compare lens and arm hypotheses without per-frame corrections."""

import json

import numpy as np
from omegaconf import OmegaConf

from scripts.fit_arm_geometry import DIR, board, fk, update
from scripts.fit_demo_motion import OUT as CACHE
from scripts.fit_demo_motion import (
    PROFILE,
    REPORT,
    ROOT,
    Track,
    events,
    g,
    interp,
    replay,
)

DOC = REPORT.parent / "wrist-lens.json"
K1 = -0.495


def optics_projection(ray, k):
    # Continue off-screen rays monotonically to avoid folding invisible corners.
    radius = np.linalg.norm(ray, axis=-1, keepdims=True)
    return ray * (1 + k * np.minimum(radius, 0.5) ** 2)


def finger(x, side, k):
    f, m, truth = [g.data[side + "_lm" + str(i)] for i in range(3)]
    p, r, focal = g.optics(x, side)

    def proj(v):
        xyz = (v - p) @ r
        return optics_projection(xyz[..., :2] / xyz[..., 2:], k) * focal + [320, 240]

    a, b = proj(f), proj(m)
    fixed = a[np.argmax(a[:, 0] - a[:, 1])]
    moving = b[np.arange(len(b)), np.argmin(b[:, :, 0] + b[:, :, 1], axis=1)]
    return np.c_[np.tile(fixed, (len(b), 1)), moving] - truth


def support(x, side, k, data):
    q, xyz, obs, truncated = data
    p, r = fk(q, side, update(x))
    origin, axes, f = g.optics(x, side)
    pts = ((xyz - p[:, None]) @ r - origin) @ axes
    uv = optics_projection(pts[:, :, :2] / np.maximum(pts[:, :, 2:], 20), k) * f + [
        320,
        240,
    ]
    residual = (uv @ DIR).max(1) - obs
    return np.where(truncated, np.minimum(0, residual), residual)


def load(task, side):
    cfg = OmegaConf.to_container(
        OmegaConf.load(ROOT / f"configs/demo_motion/{task}.yaml")
    )
    raw = json.loads((CACHE / f"{task}.json").read_text())
    rows = [r for r in raw if r["side"] == side and r["score"] >= 0.6]
    timing = json.loads(REPORT.read_text())[task]
    cases = replay.cases(PROFILE)
    ev = events()
    tracks = []
    for front in (False, True):
        group = [r for r in rows if (r["view"] == "front") == front]
        for r in group:
            ep = r["ep"]
            color = ev[task, ep, side][1]
            r["cube"] = [
                float(cases[task, ep][f"{color}_{k}"])
                for k in ("x_m", "y_m", "yaw_rad")
            ]
        tr = Track(group, task, side, cfg, front)
        lag = timing[group[0]["view"]]["timing"]["frames"]
        tr.data = (interp(tr.q.swapaxes(0, 1), 6 + lag), *tr.data[1:])
        tracks.append(tr)
    return tracks


def subset(tr, mask, stride=1):
    return tuple(a[mask][::stride] if isinstance(a, np.ndarray) else a for a in tr.data)


def metrics(values):
    return np.round(np.percentile(values, [50, 90]), 2).tolist()


def evaluate(tracks, x, k, test):
    w, b = tracks
    mask = w.ep % 5 == test
    a = support(x, w.side, k, subset(w, mask))
    errors = np.mean(abs(a), axis=1)
    top = board(x, b.side, subset(b, b.ep % 5 == test), True)
    jaw = finger(x, w.side, k)
    return {
        "n": len(a),
        "outline": metrics(errors),
        "board": metrics(np.linalg.norm(top.mean(1), axis=1)),
        "finger": metrics(np.linalg.norm(jaw.reshape(-1, 2), axis=1)),
        "episode": {
            int(i): round(float(np.median(errors[w.ep[mask] == i])), 2)
            for i in np.unique(w.ep[mask])
        },
    }


def fit(tracks, model, inner):
    w, b = tracks
    x0 = w.x.copy()
    k = K1 if "radial" in model else 0
    if "fixed" in model:
        x0[14] = 100 * np.log(1200.5 / g.data["focal"])

    def data(tr):
        return subset(tr, tr.train & ((tr.ep % 5 != 1) if inner else True), 3)

    wd, bd = data(w), data(b)
    prior = np.array([0.8, 0.8, 0.8, 0.8, 1, 3, 3, 2, 2, 2, 2, 1, 1, 1, 3.0])
    if "arm" not in model:
        prior[:8] = 0
    if "only" in model:
        prior[8:] = 0
    if "fixed" in model:
        prior[14] = 0
    free = np.flatnonzero(prior)

    def unpack(z):
        x = x0.copy()
        x[free] += prior[free] * z
        return x

    def robust(a, n):
        return a.ravel() * np.sqrt(2 * n / (a.size * (1 + np.hypot(1, a.ravel()))))

    def fun(z):
        x = unpack(z)
        err = support(x, w.side, k, wd)
        top = board(x, w.side, bd).mean(1)
        jaw = finger(x, w.side, k)
        if "robust" in model:
            ref = finger(w.x, w.side, 0)
            u = err.ravel() / 24
            contour = np.sign(u) * np.sqrt(1050 * np.log1p(u * u) / u.size)
            return np.concatenate(
                [
                    z,
                    contour,
                    robust(top / 5, 180),
                    robust(jaw / 8, 55),
                    (jaw - ref).ravel() / 4,
                    [z[7] * 3],
                ]
            )
        return np.concatenate(
            [z, robust(err / 16, 440), robust(top / 7, 80), robust(jaw / 8, 45)]
        )

    z = np.zeros(len(free))
    for _ in range(16):
        r = fun(z)
        J = np.column_stack([(fun(z + h) - r) * 1e4 for h in np.eye(len(z)) * 1e-4])
        step = np.linalg.solve(J.T @ J, -J.T @ r)
        for rate in [1, 0.5, 0.25, 0.125, 0.0625]:
            if np.linalg.norm(fun(z + rate * step)) < np.linalg.norm(r):
                z += rate * step
                break
        else:
            break
        if np.linalg.norm(step) < 1e-4:
            break
    return unpack(z), k


def compare(task, side, cfg):
    tracks = load(task, side)
    x = tracks[0].x
    inner = {}
    chosen = "robust_arm_radial" if side == "left" else "robust_arm_fixed_radial"
    for model in [
        "base",
        "lens",
        "radial",
        "arm_only",
        "robust_arm_fixed_radial",
        "robust_arm_radial",
        "robust_arm_lens",
    ]:
        a, k = (x, 0) if model == "base" else fit(tracks, model, True)
        m = evaluate(tracks, a, k, 1)
        inner[model] = m
    a, k = fit(tracks, chosen, False)
    cfg["arm"]["ta"][side] = {**update(a), "wrist_k1": k}
    result = {
        "inner": inner,
        "chosen": chosen,
        "before": evaluate(tracks, x, 0, 3),
        "after": evaluate(tracks, a, k, 3),
    }
    for stage in ["before", "after"]:
        print(
            task,
            side,
            stage,
            {key: v for key, v in result[stage].items() if key != "episode"},
            flush=True,
        )
    return result


if __name__ == "__main__":
    folder = ROOT / "configs/wrist_fit"
    folder.mkdir(exist_ok=True, parents=True)
    report = {}
    for task in ("sort", "lift", "stack"):
        cfg = OmegaConf.to_container(
            OmegaConf.load(ROOT / f"configs/demo_motion/{task}.yaml")
        )
        report[task] = {side: compare(task, side, cfg) for side in cfg["arm"]["ta"]}
        (folder / f"{task}.yaml").write_text(
            "# Experimental demo calibration, not hardware settings.\n"
            + OmegaConf.to_yaml(cfg)
        )
    DOC.write_text(json.dumps(report, indent=2))
