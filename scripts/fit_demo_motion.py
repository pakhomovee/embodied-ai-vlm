"""Estimate effective joint-to-image offsets from motion, then refine optics."""

import json

import numpy as np
from omegaconf import OmegaConf

from scripts.demo_motion_samples import (
    OUT,
    ROOT,
    TASKS,
    baseline,
    events,
    joints,
)
from scripts.fit_arm_geometry import (
    board,
    board_data,
    g,
    unpack,
    update,
    wrist,
    wrist_data,
)
from scripts.geometry_fit import PROFILE, replay

REPORT = ROOT / "experiments/records/camera-diagnostic/demo-motion.json"


def interp(path, t):
    i = int(np.floor(t))
    if i < 0 or t > len(path) - 1:
        raise ValueError(t)
    return path[i] + (t - i) * (path[min(i + 1, len(path) - 1)] - path[i])


class Track:
    def __init__(self, rows, task, side, cfg, front):
        self.task = task
        self.front = front
        self.side = side
        self.x = unpack(cfg["arm"]["ta"][side])
        self.x[15:] = np.array(cfg["cameras"]["front_viewpoint_delta_m"]) * 1000
        self.rows = rows
        self.ep = np.array([r["ep"] for r in rows])
        self.t = np.array([r["t"] for r in rows])
        self.q = np.stack(
            [
                joints(task)[i][t - 6 : t + 7]
                for i, t in zip(self.ep, self.t, strict=True)
            ]
        )
        self.q = self.q[:, :, :6] if side == "left" else self.q[:, :, -6:]
        for r, q in zip(rows, self.q[:, 6], strict=True):
            r["q"] = q
            r["board" if front else "wrist"] = r["points"]
        self.data = board_data(rows, task) if front else wrist_data(rows)
        self.train = self.ep % 5 != 3

    def residual(self, lag, delta=0, native=False):
        q = interp(self.q.swapaxes(0, 1), 6 + lag)
        x = self.x.copy()
        if self.front:
            x[15:] += delta
            return board(x, self.side, (q, *self.data[1:]), native).mean(1)
        x[8:15] += delta
        return wrist(x, self.side, (q, *self.data[1:]))

    def pairs(self, steps):
        ids = {(e, t): i for i, (e, t) in enumerate(zip(self.ep, self.t, strict=True))}
        a, b = np.array(
            [
                (i, ids[e, t + steps])
                for (e, t), i in ids.items()
                if (e, t + steps) in ids
            ]
        ).T
        mask = (
            np.ones((len(a), 2), bool)
            if self.front
            else ~(self.data[3][a] | self.data[3][b])
        )
        return a, b, mask


def timing(tracks, steps=3):
    grid = np.arange(-4, 4.01, 0.1)
    costs = []
    eps = []
    for track in tracks:
        a, b, mask = track.pairs(steps)
        sigma = 3 if track.front else 9

        # Both endpoints must have visible support in the same direction.
        def loss(d, a=a, b=b, mask=mask, sigma=sigma):
            diff = d[b] - d[a]
            return (mask * np.log1p((diff / sigma) ** 2)).sum(1)

        curves = np.stack([loss(track.residual(l)) for l in grid], axis=1)
        costs.append(curves)
        eps.append(track.ep[a])
    ep = np.concatenate(eps)
    curves = np.vstack(costs)
    train = np.unique(ep[ep % 5 != 3])
    per = np.stack([curves[ep == e].sum(0) for e in train])
    rng = np.random.default_rng(42)
    boot = grid[
        np.argmin(
            rng.multinomial(len(train), np.ones(len(train)) / len(train), 500) @ per,
            axis=1,
        )
    ]
    idx = per.sum(0).argmin()
    lag = round(float(grid[idx]), 2)
    test = curves[ep % 5 == 3].sum(0)
    return {
        "frames": lag,
        "ms": round(lag * 1000 / 30, 2),
        "interval_frames": np.round(np.percentile(boot, [2.5, 97.5]), 2).tolist(),
        "train_episodes": len(train),
        "episode_offset_quartiles": np.round(
            np.percentile(grid[per.argmin(1)], [25, 50, 75]), 2
        ).tolist(),
        "session_offsets": {
            name: round(float(grid[per[subset].sum(0).argmin()]), 2)
            for name, subset in [("A", train < 49), ("B", train >= 49)]
            if getattr(tracks[0], "task", None) == "sort"
        },
        "test_pairs": int((ep % 5 == 3).sum()),
        "test_motion_loss_change_pct": round(
            float(100 * (test[idx] / test[40] - 1)), 2
        ),
    }


def fit(tracks, lag):
    front = tracks[0].front
    scales = np.array([5, 5, 10] if front else [1, 1, 1, 0.5, 0.5, 0.5, 2])

    def objective(z):
        d = z * scales
        errors = [z]
        for tr in tracks:
            offset = lag[tr.side] if isinstance(lag, dict) else lag
            err = tr.residual(offset, d)[tr.train]
            u = err.ravel() / (5 if front else 15)
            # Pseudo-Huber residual, normalized to 80 effective observations per arm.
            errors.append(u * np.sqrt(160 / (u.size * (1 + np.hypot(1, u)))))
            if not front:
                x = tr.x.copy()
                x[8:15] += d
                lm = [g.data[tr.side + "_lm" + str(i)] for i in range(3)]
                finger = g.finger(x, tr.side, lm)
                ref = g.finger(tr.x, tr.side, lm)
                errors.extend([finger.ravel() / 16, (finger - ref).ravel() / 5])
        return np.concatenate(errors)

    z = np.zeros(len(scales))
    for _ in range(15):
        r = objective(z)
        jac = np.column_stack(
            [(objective(z + v) - r) * 1e4 for v in np.eye(len(z)) * 1e-4]
        )
        step = np.linalg.solve(jac.T @ jac, -jac.T @ r)
        for rate in (1, 0.5, 0.25, 0.125, 0.0625):
            candidate = z + step * rate
            if np.linalg.norm(objective(candidate)) < np.linalg.norm(r):
                z = candidate
                break
        else:
            break
        if np.linalg.norm(step) < 1e-4:
            break
    return z * scales


def score(tracks, lag, d):
    vals = []
    for tr in tracks:
        offset = lag[tr.side] if isinstance(lag, dict) else lag
        err = tr.residual(offset, d, True)[~tr.train]
        vals.extend(
            np.linalg.norm(err, axis=1) if tr.front else np.mean(abs(err), axis=1)
        )
    return np.round(np.percentile(vals, [50, 90]), 3).tolist()


def main(task):
    cfg = baseline(task)
    rows = json.loads((OUT / f"{task}.json").read_text())
    ev = events()
    cases = replay.cases(PROFILE)
    for r in rows:
        ep = r["ep"]
        color = ev[task, ep, r["side"]][1]
        if r["view"] != "front":
            r["cube"] = [
                float(cases[task, ep][f"{color}_{k}"])
                for k in ("x_m", "y_m", "yaw_rad")
            ]
    result = {}
    for view in sorted({r["view"] for r in rows}):
        tracks = []
        for side in cfg["arm"]["ta"]:
            selected = [
                r
                for r in rows
                if r["side"] == side and r["view"] == view and r["score"] >= 0.6
            ]
            if selected:
                tracks.append(Track(selected, task, side, cfg, view == "front"))
        stat = timing(tracks)
        lag = stat["frames"]
        d = fit(tracks, lag)
        result[view] = {
            "timing": stat,
            "short": timing(tracks, 1),
            "long": timing(tracks, 5),
            "test_n": sum(int((~tr.train).sum()) for tr in tracks),
            "before": score(tracks, 0, 0),
            "aligned": score(tracks, lag, 0),
            "geometry_only": score(tracks, 0, fit(tracks, 0)),
            "after": score(tracks, lag, d),
            "delta": d.tolist(),
        }
        if view == "front":
            result[view]["arms"] = {
                tr.side: {
                    "timing": timing([tr]),
                    "before": score([tr], 0, 0),
                    "after": score([tr], lag, d),
                }
                for tr in tracks
            }
            if len(tracks) > 1:
                offsets = {
                    s: a["timing"]["frames"] for s, a in result[view]["arms"].items()
                }
                dual = fit(tracks, offsets)
                result[view]["split_sensitivity"] = {
                    "offsets": offsets,
                    "timing_only": score(tracks, offsets, 0),
                    "shared_optics": score(tracks, offsets, d),
                    "refit": score(tracks, offsets, dual),
                    "delta": dual.tolist(),
                }
        else:
            tr = tracks[0]
            x = tr.x.copy()
            x[8:15] += d
            lm = [g.data[tr.side + "_lm" + str(i)] for i in range(3)]
            result[view]["finger_prior_px"] = [
                np.round(
                    np.percentile(
                        np.linalg.norm(g.finger(z, tr.side, lm).reshape(-1, 2), axis=1),
                        [50, 90],
                    ),
                    2,
                ).tolist()
                for z in (tr.x, x)
            ]
        print(task, view, result[view], flush=True)
        if view == "front":
            cfg["cameras"]["front_viewpoint_delta_m"] = (
                (tracks[0].x[15:] + d) / 1000
            ).tolist()
        else:
            tr = tracks[0]
            x = tr.x.copy()
            x[8:15] += d
            cfg["arm"]["ta"][tr.side] = update(x)
    folder = ROOT / "configs/demo_motion"
    folder.mkdir(exist_ok=True)
    (folder / f"{task}.yaml").write_text(
        "# Offline demo optics only. See demo-motion.json for time offsets.\n"
        + OmegaConf.to_yaml(cfg)
    )
    return result


if __name__ == "__main__":
    report = {t: main(t) for t in TASKS}
    REPORT.write_text(json.dumps(report, indent=2))
