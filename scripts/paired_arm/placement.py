"""Use independent top-only observations as a diagnostic, never move a replay cube."""

import json

import numpy as np

from scripts.phase4 import reconstruct as r

from .camera import residual, start, w
from .common import OUT


def main():
    report = {}
    for s, role in [("left", "green"), ("right", "red")]:
        a, _b = w.load("sort", s)
        x = start("sort", s)
        stats = []
        for e in np.unique(a.ep):
            if e % 5 not in (1, 3):
                continue
            mask = a.ep == e
            d = w.subset(a, mask)
            cam = r.cameras("sort", e)[0][0]
            obs = r.observation(cam, r.read("sort", e, "front"), role)
            p, _R, err = r.planar(obs, 30, np.full(len(obs[0]), 15))
            clean = (obs[5] > 1300) & (err < 4.2) & ~obs[6] & obs[4].all(1)
            rows = a.t[mask]
            before = np.abs(residual(x, s, d, np.zeros(2))).mean(1)
            for i, t in enumerate(rows):
                ix = np.flatnonzero(clean & (np.arange(len(clean)) <= t))[-3:]
                if len(ix) < 3 or t - ix[0] > 12 or np.ptp(p[ix], axis=0).max() > 2:
                    continue
                center = np.median(p[ix], axis=0)
                offset = center - d[1][i].mean(0)
                alt = (
                    d[0][i : i + 1],
                    d[1][i : i + 1] + offset,
                    d[2][i : i + 1],
                    d[3][i : i + 1],
                )
                after = abs(residual(x, s, alt, np.zeros(2))).mean()
                stats.append((int(e), int(t), before[i], after, np.linalg.norm(offset)))
        report[s] = stats
        a = np.array(stats)
        print(s, len(a), np.percentile(a[a[:, 0] % 5 == 3, 2:], [50, 90], axis=0))
    (OUT / "placement.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
