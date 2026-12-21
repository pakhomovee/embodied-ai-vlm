"""K1. Fit a shared rigid reference in the actual gripper frame."""

import json

import cv2
import numpy as np
from omegaconf import OmegaConf

from scripts import fit_wrist_lens as w
from scripts.phase4.reconstruct import cfg, g, unpack

from .common import OUT, ROOT, TASKS, base, sides, specs


def nominal():
    xs = [unpack(base(t, "right")) for t in TASKS]
    return np.mean(xs, 0)


def convert(reference, s, delta):
    p, R, f = g.optics(reference, "right")
    origin = g.ORIG[s]
    return np.r_[
        p + delta[:3] - origin[:3, 3],
        np.rad2deg(
            cv2.Rodrigues(
                origin[:3, :3].T @ R @ cv2.Rodrigues(np.deg2rad(delta[3:6]))[0]
            )[0].ravel()
        ),
        100 * np.log(f * (1 + delta[6] / 100) / g.data["focal"]),
    ]


def start(t, s):
    x = unpack(base(t, s))
    x[15:] = np.array(cfg(t, "wrist_fit")["cameras"]["front_viewpoint_delta_m"]) * 1000
    return x


def residual(x, s, d, pp):
    q, xyz, obs, trunc = d
    return w.support(x, s, w.K1, (q, xyz, obs - pp @ w.DIR, trunc))


def fit(data, s, ref, variant):
    limits = np.array([3] * 3 + [2] * 3 + ([2, 5, 5] if variant == "C3" else [0] * 3))

    def fun(z):
        d = z * limits
        x = start(data[0][0].task, s)
        x[8:15] = convert(ref, s, d)
        loss = [z * 2, (w.finger(x, s, w.K1) + np.tile(d[-2:], 2)).ravel() / 4]
        for a, b in data:
            x[:8] = start(a.task, s)[:8]
            mask = ~np.isin(a.ep % 5, [1, 3])
            if a.task == "sort":
                mask &= ~np.isin(a.ep, [4, 8, 18, 26, 29, 54, 82])
            if a.task == "stack":
                mask &= a.ep != 19
            mask &= a.t < np.array([starts[a.task, e, s][0] for e in a.ep]) - 4
            r = residual(x, s, w.subset(a, mask, 3), d[-2:]).ravel() / 18
            loss.append(np.sign(r) * np.sqrt(1300 * np.log1p(r * r) / len(r)))
        return np.concatenate(loss)

    starts = w.events()
    z = np.zeros(9)
    for _ in range(12):
        y = fun(z)
        J = np.array([(fun(z + h) - y) * 1000 for h in np.eye(9) * 0.001]).T
        step = np.linalg.solve(J.T @ J + np.eye(9), J.T @ y)
        z = min(
            [np.clip(z - a * step, -1, 1) for a in [1, 0.5, 0.2, 0]],
            key=lambda t: np.linalg.norm(fun(t)),
        )
    return z * limits


def evaluate(pair, x, pp, part):
    a, b = pair
    mask = a.ep % 5 == part
    r = residual(x, a.side, w.subset(a, mask), pp)
    jaw = w.finger(x, a.side, w.K1) + np.tile(pp, 2)
    pcb = w.board(x, b.side, w.subset(b, b.ep % 5 == part), True)
    result = {
        "n": len(r),
        "outline": w.metrics(abs(r).mean(1)),
        "finger": w.metrics(np.linalg.norm(jaw.reshape(-1, 2), axis=1)),
        "board": w.metrics(np.linalg.norm(pcb.mean(1), axis=1)),
    }
    for name, m in [("early", a.ep[mask] < 49), ("late", a.ep[mask] >= 49)]:
        if m.any():
            result[name] = w.metrics(abs(r[m]).mean(1))
    return result


def main():
    report = {}
    for s in ["right", "left"]:
        data = [w.load(t, s) for t in TASKS if s in sides(t)]
        ref = nominal()
        for v in ["C1", "C2", "C3", "C0"]:
            d = fit(data, s, ref, v) if v in ["C2", "C3"] else np.zeros(9)
            for pair in data:
                t = pair[0].task
                x = start(t, s)
                if v != "C0":
                    x[8:15] = convert(ref, s, d)
                report.setdefault(t + "-" + s, {})[v] = {
                    "delta": d.tolist(),
                    "model": {
                        **w.update(x),
                        "wrist_k1": w.K1,
                        "wrist_center_shift_px": d[-2:].tolist(),
                    },
                    "validation": evaluate(pair, x, d[-2:], 1),
                    "test": evaluate(pair, x, d[-2:], 3),
                }
    export(report)
    (OUT / "camera.json").write_text(json.dumps(report, indent=2))
    for k, a in report.items():
        for v, o in a.items():
            print(k, v, o["validation"]["outline"], o["test"])


def export(report):
    for t in TASKS:
        c = cfg(t, "wrist_fit").copy()
        c["arm"] = {
            "simulation_travel_deg": specs()["B2"]["travel"],
            "ta": {
                s: report[t + "-" + s]["C3" if s == "left" else "C2"]["model"]
                for s in sides(t)
            },
        }
        (ROOT / f"configs/paired_arm/{t}.yaml").write_text(
            "# Experimental B2 travel and paired optical candidate only.\n"
            + OmegaConf.to_yaml(c)
        )


if __name__ == "__main__":
    main()
