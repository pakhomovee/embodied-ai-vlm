"""Experimental Sort-left poses and independent temporal prediction checks."""

from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from scripts.occlusion.fusion import edge_support, refine
from scripts.occlusion.report import NEW, OUT, get, projection, r
from scripts.phase4.validate import native

from .solver import polish

DEST = OUT.parent / "stereo"


def blind_pair(cams, arms, raw, blocked, enhanced):
    obs = []
    edges = []
    for j, c in enumerate(cams):
        data = [
            [True, None, None] if skip else a
            for a, skip in zip(raw[j], blocked, strict=True)
        ]
        obs.append(r.observation(c, data, "green"))
        edges.append(edge_support(c, data, "green") if j else None)
    x, A, *_ = refine("sort", obs, arms, edges=edges)
    before = np.c_[x / 1000, r.quat(A)]
    return before, polish(
        "sort", "left", "green", cams, arms, enhanced, before, blocked
    )


def check(x, cams, raw):
    # Fraction of the complete in-frame outline supported by an observed
    # contour. An occluded segment cannot certify the pose.
    score = np.zeros((len(x), 2))
    for j, c in enumerate(cams[:2]):
        for i, v in enumerate(projection(x, c, "sort", np.arange(len(x)))):
            a = raw[j][i][2]
            if raw[j][i][0] or a is None or not np.isfinite(v).all():
                continue
            hull = cv2.convexHull(v.astype("f"))[:, 0]
            line = np.array(a[1], "f")
            seg = np.roll(hull, -1, 0) - hull
            arc = np.r_[0, np.linalg.norm(seg, axis=1).cumsum()]
            s = arc[-1] * (np.arange(64) + 0.5) / 64
            k = np.searchsorted(arc, s) - 1
            q = hull[k] + seg[k] * ((s - arc[k]) / np.diff(arc)[k])[:, None]
            q = q[((q > 4) & (q < [635, 475])).all(1)]
            if len(q) >= 16:
                score[i, j] = np.mean(
                    [
                        abs(cv2.pointPolygonTest(line, tuple(pt), True)) <= (3, 12)[j]
                        for pt in q
                    ]
                )
    return score


def run(e):
    cams, arms = r.cameras("sort", e, "unified")
    raw = [get("sort", e, c[0]) for c in cams]
    with np.load(NEW / f"sort-{e}.npz") as data:
        old = data["green"]
        partial = data["green_front"][:, 6].astype(bool)
        blocked = data["green_blind"]
    new = polish("sort", "left", "green", cams, arms, raw, old)
    changed = (old[:, :7] != new[:, :7]).any(1)
    scores = np.stack([check(x, cams, raw) for x in (old, new)], 1)
    # No metric covariance available for these revisions. Withdraw A on
    # partial / refitted frames. Weak support is prediction only.
    test = partial | changed
    new[test, 7] = np.maximum(new[test, 7], 1)
    weak = test & (scores[:, 1].min(1) < 0.45)
    new[weak, 7] = np.maximum(new[weak, 7], 2)
    new[test, 8:] = np.nan
    output = {"green": new, "partial": partial, "changed": changed, "support": scores}
    measured = [r.read("sort", e, "front"), *raw[1:]]
    for key, pair in [
        ("fit", (old, new)),
        (
            "blind",
            blind_pair(cams, arms, measured, blocked, raw) if e % 5 == 3 else None,
        ),
    ]:
        if pair is None:
            continue
        for j, c in enumerate(cams[:2]):
            a = np.column_stack(
                [
                    native(
                        x[:, :3] * 1000,
                        r.matrix(x[:, 3:7]),
                        c,
                        raw[j],
                        "green",
                        30,
                        r.timing("sort")[c[0]],
                    )
                    for x in pair
                ]
            )
            if key == "blind":
                a[~blocked] = np.nan
            output[key + "_" + c[0]] = a
    np.savez_compressed(DEST / f"{e}.npz", **output)
    print(e, flush=True)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(run, sorted(range(100), key=lambda e: e % 5 != 3)))
