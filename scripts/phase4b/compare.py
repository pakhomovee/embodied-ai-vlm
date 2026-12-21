"""Paired regression measurements and response to loaded contact intervals."""

import json

import numpy as np

from scripts.phase4.benchmark import dist, spans
from scripts.phase4.physics import TICKS

from .measure import compare, dump, signals
from .regression import candidate
from .track import OUT, TRACK, keys, r


def responses(meta, arm, c, points, t, e, mode):
    for k, role in enumerate(meta["roles"]):
        cube = c[:, k]
        for j, s in enumerate(meta["sides"]):
            links = [i for i, n in enumerate(meta["names"]) if n.startswith(s + "/")]
            hit = points[
                (points[:, 1] == k)
                & np.isin(points[:, 2], links)
                & (dist(points[:, 9:12]) > 1e-5)
            ]
            if not len(hit):
                continue
            occupied = np.zeros(len(cube), bool)
            occupied[hit[:, 0].astype(int)] = True
            for a, b in spans(occupied, 1):
                group = hit[(hit[:, 0] >= a) & (hit[:, 0] <= b)]
                i = max(0, a - 1)
                # Retain short impact responses separately from sustained contacts.
                end = min(len(cube) - 1, b + 8)
                delta = cube[end, :3] - cube[i, :3]
                U = r.matrix(cube[[i, end], 3:7])
                R = r.matrix(arm[[i, end], j, 21:25])
                rel = np.einsum(
                    "ni,nij->nj", cube[[i, end], :3] - arm[[i, end], j, 18:21], R
                )
                vertical = abs(U[1, 2]).max()
                norm = (group[:, 6:9] * group[:, 9:12]).sum(1)
                shear = dist(group[:, 9:12] - group[:, 6:9] * norm[:, None])
                fingers = {
                    meta["names"][int(idx)].split("/")[-1] for idx in group[:, 2]
                }
                yield {
                    "task": t,
                    "episode": e,
                    "role": role,
                    "arm": s,
                    "mode": mode,
                    "first_tick": a,
                    "last_tick": b,
                    "observed_until": end,
                    "links": sorted(fingers),
                    "normal_ns": float(sum(abs(norm))),
                    "shear_ns": float(sum(shear)),
                    "peak_speed_mps": float(dist(cube[a : end + 1, 7:10]).max()),
                    "minimum_separation_m": float(group[:, 12].min()),
                    "dx_m": float(delta[0]),
                    "dy_m": float(delta[1]),
                    "dz_m": float(delta[2]),
                    "relative_motion_m": float(dist(rel[1] - rel[0])),
                    "rotation_rad": float(r.angle(U[1] @ U[0].T)),
                    "tilt_rad": float(np.arccos(np.clip(vertical, 0, 1))),
                    "censored": end == len(cube) - 1,
                }


def flags(c, pts):
    result = []
    for k in range(c.shape[1]):
        p = pts[pts[:, 1] == k]
        depth = np.zeros(len(c))
        np.minimum.at(depth, p[:, 0].astype(int), p[:, 12])
        for a, b in spans(depth < -0.002, 7):
            result.append([k, "deep", a, b, float(depth[a : b + 1].min())])
        x = c[:, k]
        if not np.isfinite(x).all() or not np.isfinite(p).all():
            raise ValueError("Nonfinite simulation")
        turn = np.rad2deg(
            r.angle(r.matrix(x[8:, 3:7]) @ r.matrix(x[:-8, 3:7]).transpose(0, 2, 1))
        )
        for a, b in spans(turn > 45, 1):
            result.append([k, "rotation", a, b + 8, float(turn[a : b + 1].max())])
        acc = dist(np.diff(x[:, 7:10], axis=0) * 240 + [0, 0, 9.81])
        free = (x[1:, 15] == 0) & (x[:-1, 15] == 0)
        for a, b in spans(free & (acc > 2), 2):
            result.append([k, "free_accel", a + 1, b + 1, float(acc[a : b + 1].max())])
    return result


def main():
    metrics = []
    impacts = []
    runs = []
    timeline = []
    for t, e in keys():
        truth = dict(np.load(TRACK / f"{t}-{e}.npz"))
        path = candidate(t, e)
        d, b, _, series = compare(t, e, path, tracks=truth, detail=True)
        metrics.extend(d)
        timeline.extend(x for x in b if x["source"] == "physx")
        for p in series:
            p["signals"] = [u[4:7] + u[8:14] for u in p["signals"]]
        (OUT / f"series/{t}-{e}-trial.js").write_text(
            "loadTrial("
            + json.dumps(series, allow_nan=False, default=lambda x: x.item())
            + ")"
        )
        for mode, path in [
            ("base", TICKS / f"{t}-{e}-3b-base.npz"),
            ("trial", candidate(t, e)),
        ]:
            meta, arm, cube, pt = signals(path)
            if mode == "base":
                ref = meta
            else:
                assert (
                    meta["input_hash"] == ref["input_hash"]
                    and meta["mass"] == ref["mass"]
                )
            runs.append(
                {
                    "task": t,
                    "episode": e,
                    "mode": mode,
                    "terminal": meta["terminal"],
                    "config": meta["config"],
                    "input_hash": meta["input_hash"],
                    "seed": meta["seed"],
                    "flags": flags(cube, pt),
                }
            )
            impacts.extend(responses(meta, arm, cube, pt, t, e, mode))
    dump("contact_response", impacts)
    dump("trial_metrics", metrics)
    dump("trial_events", timeline)
    (OUT / "runs.json").write_text(json.dumps(runs))


if __name__ == "__main__":
    main()
