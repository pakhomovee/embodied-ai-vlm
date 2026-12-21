"""Estimate changes across Sort recordings. No per-period wrist tuning."""

import json

import cv2
import duckdb
import numpy as np

from scripts.geometry_samples import frame
from scripts.phase4.tables import save
from scripts.unified.fit import angles
from scripts.unified.validate import OUT as OLD
from scripts.unified.validate import stat

from .extract import OUT, TASKS


def compare(a):
    a = a[np.isfinite(a).all(1)]
    e = np.unique(a[:, 0])
    x = np.array([np.median(a[a[:, 0] == i, 1]) for i in e])
    l = x[e < 49]
    h = x[e >= 49]
    rng = np.random.default_rng(42)

    def draw(y):
        return np.median(rng.choice(y, (2000, len(y))), 1)

    delta = draw(h) - draw(l)

    def cost(i):
        return sum(((y - y.mean()) ** 2).sum() for y in (x[:i], x[i:]))

    start = max(2, len(e) // 10)
    return {
        "early": stat(l),
        "late": stat(h),
        "change95": np.percentile(delta, [2.5, 97.5]).tolist(),
        "break_episode": int(e[min(range(start, len(e) - start + 1), key=cost)]),
    }


def matched(a, deg):
    # ep,error,edge or phase,5 joints,opening. One pair per episode.
    l = a[a[:, 0] < 49]
    h = a[a[:, 0] >= 49]
    choices = []
    for i, x in enumerate(l):
        d = (h[:, 3:] - x[3:]) / deg
        d[:, -1] *= deg / 5
        ok = (np.abs(d).max(1) <= 1) & (h[:, 2] == x[2])
        for j in np.flatnonzero(ok):
            choices.append((float(d[j] @ d[j]), i, j))
    used = set()
    pairs = []
    for dist, i, j in sorted(choices):
        if l[i, 0] in used or h[j, 0] in used:
            continue
        used.update([l[i, 0], h[j, 0]])
        pairs.append([*l[i, :2], *h[j, :2], dist])
    return {
        "pairs": pairs,
        "early": stat([a[1] for a in pairs]),
        "late": stat([a[3] for a in pairs]),
    }


def main():
    rows = json.loads((OLD / "rows.json").read_text())
    gray = np.stack(
        [cv2.imread(str(frame("sort", e, "front", 0)), 0) for e in range(100)]
    )
    ref = np.median(gray[[0, 2, 4, 5, 7, 9]], 0).astype("uint8")

    def centers(g):
        result = []
        for image, centers, region in [
            (g, [190, 437], slice(145, 325)),
            (g.T, [106, 361], slice(250, 400)),
        ]:
            for center in centers:
                profile = np.median(image[region, center - 52 : center + 52], 0)
                hit = np.where(profile < 135)[0]
                result.append(np.median(hit) + center - 52 if len(hit) else np.nan)
        return np.array(result)

    def track(g):
        x = centers(g) - centers(ref)
        return [np.nanmedian(x[:2]), np.nanmedian(x[2:]), np.isfinite(x).sum()]

    shift = np.array([track(g) for g in gray])
    report = {"overhead": [compare(np.c_[np.arange(100), x]) for x in shift.T]}
    logs = []
    for s in ["left", "right"]:
        data = duckdb.sql(
            f"""select episode,abs(wrist_fit) as err,axis*4+edge as id,frame from '{OUT}/tape_observations.parquet' where task={TASKS.index("sort")} and "left"={int(s == "left")} order by episode,frame,id"""
        ).fetchnumpy()
        a = np.stack(list(data.values()), 1).astype(float)
        a = np.c_[a[:, :3], angles("sort", s, a[:, [0, 3]])]
        b = np.array(
            [
                [x["episode"], x["errors"][2], x["dt"], *x["q"]]
                for x in rows
                if x["view"] == s + "_wrist" and x["errors"][2] is not None
            ]
        )
        for k, x in [("tape", a), ("cube", b)]:
            report[s + k] = {
                "by_episode": compare(x),
                "pooled": [stat(y[:, 1]) for y in (x[x[:, 0] < 49], x[x[:, 0] >= 49])],
                "strict": matched(x, 2),
                "broad": matched(x, 5),
            }
        e = np.arange(100)

        def aggregate(x, e=e):
            return np.array(
                [np.median(x[x[:, 0] == i, 1]) if i in x[:, 0] else np.nan for i in e]
            )

        logs.append(
            {
                "episode": e,
                "left": e * 0 + int(s == "left"),
                "late": e >= 49,
                "overhead": shift,
                "tape_mm": aggregate(a),
                "unified_cube_px": aggregate(b),
            }
        )
    save(OUT / "sort_periods.parquet", logs)
    (OUT / "periods.json").write_text(json.dumps(report))


if __name__ == "__main__":
    main()
