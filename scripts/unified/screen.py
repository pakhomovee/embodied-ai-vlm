"""Finite-difference identifiability and grouped diagnostic fits. Never alter the robot."""

import json

import numpy as np

from scripts.mount_fit import right as h
from scripts.paired_arm.common import TASKS, sides

from .fit import OUT, m, r

SCALES = np.r_[[3] * 3, [1] * 5, [0.01] * 5, 0.5, 0.5, [1] * 3, [1] * 3]
MODELS = {
    "base": [0, 1, 2],
    "zero": list(range(8)),
    "span": list(range(13)),
    "fold": list(range(8)) + [13],
    "load": list(range(8)) + [14],
    "mount": list(range(15, 21)),
    "joint": list(range(21)),
}


def adjust(q, z):
    a = q.copy()
    a[:, :5] = q[:, :5] * (1 + z[8:13]) + z[3:8]
    a[:, 0] += z[13] * np.tanh((q[:, 1] - q[:, 2] + 188) / 8)
    a[:, 1] += z[14] * np.cos(np.deg2rad(q[:, 1]))
    return a


def delta(x, s, z):
    y = x.copy()
    y[5:8] += z[:3]
    o, R, f = m.optics(y, s)
    A = m.rot(z[18:21])
    return y, o + z[15:18], A @ R, f, A


def demo(t, s):
    a, b = m.w.load(t, s)
    x = m.start(t, s)

    def residual(z):
        y, o, R, f, A = delta(x, s, z)
        q, xyz, obs, trunc = a.data
        d = (
            m.projection(m.local(adjust(q, z), xyz, s, y), o, R, f, m.w.K1) @ r.DIR
        ).max(1) - obs
        bd = list(m.board_data(b, y, np.ones(len(b.ep), bool), 1))
        bd[:2] = m.w.fk(adjust(b.data[0], z), s, m.w.update(y))
        pcb = m.board_err(m.B[:3, 3] * 1000 + z[15:18], A @ m.B[:3, :3], bd).mean(1)
        return np.r_[
            np.where(trunc, np.minimum(0, d), d).ravel() / np.sqrt(16), pcb.ravel() * 2
        ]

    ep = np.r_[np.repeat(a.ep, 16), np.repeat(b.ep, 2)]
    valid = np.ones(len(ep), bool)
    if t == "sort":
        valid &= ~np.isin(ep, [4, 8, 18, 26, 29, 54, 82])
    if t == "stack":
        valid &= ep != 19
    return residual, ep, valid, len(a.ep) * 16


def screen(fun, ep, valid, N):
    init = np.zeros(len(SCALES))
    y = fun(init)
    J = np.stack([(fun(v) - y) / 0.001 for v in np.diag(SCALES * 0.001)], 1)
    train = valid & ~np.isin(ep % 5, [1, 3])
    weight = 1 / np.hypot(1, y[train] / 5)
    M = J[train] * weight[:, None]
    _u, d, vt = np.linalg.svd(M, full_matrices=False)
    report = {"singular": d.tolist(), "weakest": vt[-1].tolist()}
    # Cluster bootstrap over the local normal equations, one cluster per episode.
    rng = np.random.default_rng(42)
    ids = ep[train]
    terms = []
    for i in np.unique(ids):
        mask = ids == i
        G = M[mask]
        terms.append(np.c_[G.T @ G, -G.T @ (y[train] * weight)[mask]])
    n = len(terms)
    w = rng.multinomial(n, np.full(n, 1 / n), size=2000)
    equations = (w @ np.array(terms).reshape(n, -1)).reshape(2000, len(init), -1)
    draws = np.linalg.solve(
        equations[:, :, :-1] + 2500 * np.eye(len(init)), equations[:, :, -1:]
    )[:, :, 0]
    report["local_ci"] = np.percentile(
        np.clip(draws, -1, 1) * SCALES, [2.5, 97.5], axis=0
    ).tolist()
    report["correlation"] = np.corrcoef(draws.T).round(5).tolist()
    for name, ids in {"baseline": [], **MODELS}.items():
        z = init.copy()
        if ids:
            H = M[:, ids]
            z[ids] = np.clip(
                np.linalg.solve(
                    H.T @ H + 2500 * np.eye(len(ids)), -H.T @ (y[train] * weight)
                ),
                -1,
                1,
            )
        v = fun(z * SCALES)
        out = {}
        for part in [1, 3]:
            a = np.abs(v[:N].reshape(-1, 16)).mean(1) * 4
            b = np.linalg.norm(v[N:].reshape(-1, 2), axis=1) / 2
            out[str(part)] = [
                float(np.median(a[ep[:N:16] % 5 == part])),
                float(np.median(b[ep[N::2] % 5 == part])),
            ]
        report[name] = {"z": (z * SCALES).tolist(), "errors": out}
    return report


def checker():
    ev = json.loads((h.OUT / "evidence.json").read_text())
    model = r.cfg("sort", "mount_fit")["arm"]["ta"]["right"]
    obs = {k: tuple(map(np.array, ev["grids"][k])) for k in ev["representatives"]}
    arm = h.ta.c.wrist_model("sort", "right", np.zeros(11))

    def fun(z):
        out = []
        for q, xyz, uv in obs.values():
            p, A = h.ta.c.gripper_pose(adjust(q[None], z)[0], "right", arm)
            o, R = h.relative_camera(model)
            out.append(
                (
                    m.projection(
                        (xyz - p - z[:3]) @ A,
                        o + z[15:18],
                        m.rot(z[18:21]) @ R,
                        ev["lens"]["focal_px"],
                        ev["lens"]["k1"],
                    )
                    - uv
                ).ravel()
            )
        return np.concatenate(out)

    y = fun(np.zeros(21))
    J = np.stack([(fun(d) - y) / 0.001 for d in np.diag(SCALES * 0.001)], 1)
    return np.linalg.svd(J, compute_uv=False).tolist()


if __name__ == "__main__":
    data = {"TA_singular": checker()}
    for t in TASKS:
        for s in sides(t):
            d = screen(*demo(t, s))
            data[t + "-" + s] = d
            print(
                t,
                s,
                {
                    k: np.round(d[k]["errors"]["1"], 2).tolist()
                    for k in ["baseline", *MODELS]
                },
                flush=True,
            )
    (OUT / "screen.json").write_text(json.dumps(data, indent=2))
