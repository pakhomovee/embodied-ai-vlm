"""Fresh overhead-only planar anchors and simultaneous wrist observations, mm and pixels."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.geometry_samples import events
from scripts.paired_arm.common import PROFILE, ROOT, recorded, replay
from scripts.phase4 import reconstruct as r

OUT = ROOT / "runs/unified"


def stable(p, R, valid):
    good = np.flatnonzero(valid)
    result = np.zeros(len(p), bool)
    if len(good) < 5:
        return result
    groups = np.lib.stride_tricks.sliding_window_view(good, 5)
    a = np.arctan2(R[:, 1, 0], R[:, 0, 0])[groups]
    turn = np.ptp(np.unwrap(4 * a, axis=1), axis=1) / 4
    keep = (
        (np.ptp(groups, axis=1) <= 10)
        & (turn < np.deg2rad(3))
        & (np.linalg.norm(np.ptp(p[groups], axis=1), axis=1) < 1.5)
    )
    result[groups[keep, 2]] = True
    return result


def extract(job):
    t, e = job
    cams, arms = r.cameras(t, e)
    raw = [r.read(t, e, a[0]) for a in cams]
    out = {}
    for j, s in enumerate(arms, 1):
        cams[j][0]
        q = recorded(t, e, s)
        start, role = events().get((t, e, s), (0, "green" if s == "left" else "red"))
        if role not in ("red", "green"):
            continue
        obs = r.observation(cams[0], raw[0], role)
        p, R, err = r.planar(obs, 30, np.full(len(q), 15))
        tip = np.stack([gp + gr @ [14, 0, -98] for gp, gr, _ in arms.values()], axis=1)
        gap = np.linalg.norm(tip - p[:, None], axis=2).min(1)
        valid = (obs[5] > 1200) & ~obs[6] & obs[4].all(1) & (err < 4.2) & (gap > 38)
        lock = stable(p, R, valid)
        wrist = r.observation(cams[j], raw[j], role)
        ix = np.arange(len(q))
        # Never fit carried cubes from a table-plane projection.
        use = (
            lock
            & (ix < start - 4)
            & ~wrist[6]
            & (wrist[5] > 1800)
            & (wrist[4].sum(1) >= 5)
        )
        rows = []
        for i in ix[use]:
            hull = np.array(raw[j][i][1 if role == "red" else 2][2])
            H = hull @ r.DIR
            pts = hull[H.argmax(0)]
            visible = ((pts > 2) & (pts < [637, 477])).all(1)
            rows.append(
                np.r_[
                    e,
                    i,
                    start,
                    p[i],
                    R[i].ravel(),
                    H.max(0),
                    visible,
                    err[i],
                    gap[i],
                    wrist[5][i],
                ]
            )
        out[s] = np.array(rows).reshape(-1, 50)
        out[s + "_flags"] = np.c_[valid, lock, wrist[6], obs[6], gap, err]
    np.savez_compressed(OUT / f"{t}-{e}.npz", **out)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(extract, replay.cases(PROFILE)))
