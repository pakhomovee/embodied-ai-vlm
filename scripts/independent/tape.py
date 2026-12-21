"""Pair opposite tape edges, lock both to one surveyed strip before scoring."""

import json

import numpy as np

from scripts.paired_arm.common import sides
from scripts.phase4.tables import save
from scripts.unified.validate import OUT as OLD
from scripts.unified.validate import PROFILES, rays, stat, world

from .extract import OUT, TASKS

STRIPS = [[147, 163, 334, 349], [204, 220, 380, 395]]


def match(t, s, first, last):
    a = np.vstack(
        [
            np.column_stack([np.full(len(x), e), x])
            for e in range(first, last)
            if len(x := np.load(OUT / f"cache/{t}-{s}-{e}.npz")["lines"])
        ]
    )
    edges = np.load(OLD / f"tape-{t}-{first}.npz")["edges"]
    # Use the earlier physical mount hypothesis for association only.
    xyz = rays(
        np.linspace(a[:, 2:4], a[:, 4:6], 5, axis=1), *world(t, s, a, "mount_fit", 0), 0
    )[:, :, :2]
    selected = []
    for j, levels in enumerate(STRIPS):
        normal = xyz[:, :, j]
        along = xyz[:, :, 1 - j]
        good = (
            (np.ptp(normal, 1) < 5)
            & (np.ptp(along, 1) > 10)
            & (along.min(1) > 0)
            & (along.max(1) < edges.shape[j] - 1)
        )
        ix = np.where(good)[0]
        groups = {}
        for i in ix:
            groups.setdefault(tuple(a[i, :2]), []).append(i)
        for group in groups.values():
            best = {}
            for i in group:
                for h in group:
                    width = normal[h].mean() - normal[i].mean()
                    if not 11 <= width <= 21:
                        continue
                    lo = max(along[i].min(), along[h].min())
                    hi = min(along[i].max(), along[h].max())
                    if hi - lo < 9:
                        continue
                    b = int(abs(np.array(levels[::2]) - normal[i].mean()).argmin()) * 2
                    if abs(levels[b] - normal[i].mean()) > 25:
                        continue
                    pair = []
                    for l, k in [(i, b), (h, b + 1)]:
                        u = round(along[l].mean())
                        m = levels[k]
                        vals = np.where(
                            (edges if j == 0 else edges.T)[u - 1 : u + 2, m - 5 : m + 6]
                        )[1]
                        if len(vals) < 2:
                            break
                        pair.append([*a[l], j, k, m + np.median(vals) - 5, width])
                    cost = (
                        abs(width - 16)
                        + 0.2 * abs(levels[b] - normal[i].mean())
                        - 0.03 * (hi - lo)
                    )
                    if len(pair) == 2 and (b not in best or cost < best[b][0]):
                        best[b] = cost, pair
            for _, pair in best.values():
                selected.extend(pair)
    x = np.array(selected)
    print(t, s, first, len(a), len(x), flush=True)
    if not len(x):
        return None
    d = {
        "task": x[:, 0] * 0 + TASKS.index(t),
        "left": x[:, 0] * 0 + int(s == "left"),
        "episode": x[:, 0],
        "frame": x[:, 1],
        "segment": x[:, 2:6],
        "axis": x[:, 8],
        "edge": x[:, 9],
        "target_mm": x[:, 10],
        "width_mm": x[:, 11],
    }
    for profile in PROFILES:
        q = rays(((x[:, 2:4] + x[:, 4:6]) / 2)[:, None], *world(t, s, x, profile, 0), 0)
        d[profile] = q[np.arange(len(x)), 0, x[:, 8].astype(int)] - x[:, 10]
    return d


if __name__ == "__main__":
    data = []
    report = {}
    for t in TASKS:
        for s in sides(t):
            for start, end in (
                [(0, 49), (49, 100)]
                if t == "sort"
                else [(0, 50 if t == "lift" else 100)]
            ):
                d = match(t, s, start, end)
                if d is None:
                    continue
                data.append(d)
                report[f"{t}-{s}-{start}"] = {
                    k: [stat(abs(d[k][d["episode"] % 5 == split])) for split in [1, 3]]
                    for k in PROFILES
                }
    save(OUT / "tape_observations.parquet", data)
    (OUT / "tape.json").write_text(json.dumps(report))
