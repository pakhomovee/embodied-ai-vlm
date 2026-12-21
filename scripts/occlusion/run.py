"""Re-estimate tracks and test against genuinely unused camera/time observations."""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from scripts.phase4.validate import native
from scripts.phase4b.track import TRACK, dist, keys, r, roles, solve

from .fusion import edge_support, hide, refine
from .masks import OUT, get


def run(key):
    t, e = key
    dest = OUT / f"v4/{t}-{e}.npz"
    if dest.exists():
        return
    cams, arms = r.cameras(t, e, "unified")
    raw = [r.read(t, e, c[0]) for c in cams]
    enhanced = [get(t, e, c[0]) for c in cams]
    old = dict(np.load(TRACK / dest.name))
    out = {}
    n = len(raw[0])
    ix = np.arange(n)
    blind = (ix + e) % 13 < 3
    for role in roles(t):
        orig = [r.observation(c, a, role) for c, a in zip(cams, raw, strict=True)]
        obs = [r.observation(c, a, role) for c, a in zip(cams, enhanced, strict=True)]
        # Top color thresholds were calibrated separately for the overhead exposure.
        obs[0] = orig[0]
        edges = [
            None if j == 0 else edge_support(c, enhanced[j], role)
            for j, c in enumerate(cams)
        ]
        p, A, q, sig = refine(t, obs, arms, edges=edges)
        before = old[role]
        out[role] = np.c_[p / 1000, r.quat(A), q, sig[:, 0] / 1000, sig[:, 1]]
        out[role + "_visible"] = np.stack(
            [(o[5] > (100 if j == 0 else 1450)) & ~o[6] for j, o in enumerate(obs)], 1
        )
        if e % 5 in [1, 3]:
            h, B, *_ = solve([hide(u, None, blind) for u in orig], arms, t)
            k, U, *_ = refine(t, [hide(u, None, blind) for u in obs], arms, edges=edges)
        for j, c in enumerate(cams):
            view = c[0]
            dt = r.timing(t)[view]

            def score(v, M, j=j, c=c, dt=dt, role=role):
                return native(v, M, c, raw[j], role, 30, dt)

            metrics = np.full((n, 11), np.nan)
            metrics[:, 0] = old[role + "_" + view][:, 0]
            metrics[:, 1] = score(p, A)
            metrics[:, 7] = native(
                before[:, :3] * 1000,
                r.matrix(before[:, 3:7]),
                c,
                enhanced[j] if j else raw[j],
                role,
                30,
                dt,
            )
            metrics[:, 8] = native(p, A, c, enhanced[j] if j else raw[j], role, 30, dt)
            if e % 5 in [1, 3]:
                metrics[:, 2] = old[role + "_" + view][:, 1]
                omitted = list(obs)
                omitted[j] = hide(obs[j], j, blind)
                loc, rot, *_ = refine(t, omitted, arms, j, edges=edges)
                metrics[:, 3] = score(loc, rot)
                metrics[~np.isfinite(metrics[:, 2]), 3] = np.nan
                metrics[blind, 9] = native(
                    h, B, c, enhanced[j] if j else raw[j], role, 30, dt
                )[blind]
                metrics[blind, 10] = native(
                    k, U, c, enhanced[j] if j else raw[j], role, 30, dt
                )[blind]
                metrics[blind, 4] = score(h, B)[blind]
                metrics[blind, 5] = score(k, U)[blind]
            # Partial-view subset is defined once from the original observations.
            near = (
                np.min(
                    [
                        dist(before[:, :3] * 1000 - (g + B0 @ [14, 0, -98]))
                        for g, B0, _ in arms.values()
                    ],
                    axis=0,
                )
                < 85
            )
            metrics[:, 6] = ((orig[0][5] < 1650) | ~orig[j][4].all(1)) & near
            out[role + "_" + view] = metrics
        out[role + "_blind"] = blind
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(dest)
    print(t, e, flush=True)


if __name__ == "__main__":
    (OUT / "v4").mkdir(exist_ok=True, parents=True)
    jobs = sorted(keys(), key=lambda x: (x[0] != "sort", x[1] % 5 != 1, x[1] % 5 != 3))
    if "validation" in sys.argv:
        jobs = [k for k in jobs if k[0] == "sort" and k[1] % 5 == 1]
    with ProcessPoolExecutor(5) as pool:
        list(pool.map(run, jobs))
