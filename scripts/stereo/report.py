"""Rebuild visual overlays from the actual pose arrays, with no image alignment."""

import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.occlusion.frames import path
from scripts.occlusion.report import hull, paired

from .run import DEST, NEW, OUT, get, projection, r


def segments(poly, mask, threshold):
    if not mask or not poly:
        return
    contour = np.array(mask, "f")
    poly = np.asarray(poly)
    for a, b in zip(poly, np.roll(poly, -1, 0), strict=True):
        points = np.linspace(a, b, max(2, int(np.linalg.norm(a - b) / 2) + 1))
        for x, y in itertools.pairwise(points):
            mid = (x + y) / 2
            if (
                (mid > 3).all()
                and (mid < [636, 476]).all()
                and abs(cv2.pointPolygonTest(contour, tuple(mid), True)) <= threshold
            ):
                yield np.r_[x, y].round(1).tolist()


def tile(e, i, v, record, after):
    im = cv2.imread(str(path("sort", e, i, v)))
    old, new, _mask, _, lines = record
    scale = 3 if v == "front" else 0.625
    center = (
        np.array([350, 116] if e == 8 else [500, 210])
        if v == "front"
        else np.array([320, 240])
    )
    offset = np.array([200, 150]) - scale * center
    im = cv2.warpAffine(im, np.c_[scale * np.eye(2), offset], (400, 300))

    def point(p):
        return tuple(np.rint(scale * np.array(p) + offset).astype(int))

    if after:
        for a, b in zip(new, np.roll(new, 1, 0), strict=True):
            n = int(np.linalg.norm(np.subtract(point(a), point(b))) / 6) + 2
            arr = np.linspace(a, b, n)
            for x, y in zip(arr[::2], arr[1::2], strict=False):
                cv2.line(im, point(x), point(y), (255, 230, 30), 1, cv2.LINE_AA)
        for seg in lines:
            cv2.line(im, point(seg[:2]), point(seg[2:]), (255, 230, 30), 2, cv2.LINE_AA)
    else:
        cv2.polylines(
            im,
            [np.array([point(p) for p in old], np.int32)],
            True,
            (36, 145, 255),
            2,
            cv2.LINE_AA,
        )
    return im


def header(title):
    bar = np.full((38, 1600, 3), 32, np.uint8)
    cv2.putText(
        bar,
        title,
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.63,
        (250, 250, 250),
        1,
        cv2.LINE_AA,
    )
    return bar


def main():
    (DEST / "series").mkdir(exist_ok=True)
    stats = {}
    catalog = {}
    images = []
    counts = np.zeros(5, int)
    for e in range(100):
        key = f"sort-{e}"
        catalog[key] = ["green"]
        data = json.loads((OUT / f"series/{key}.js").read_text()[8:-1])
        g = data["objects"]["green"]
        data["objects"] = {"green": g}
        frames = np.array(data["frames"])
        cams, _ = r.cameras("sort", e, "unified")
        with np.load(NEW / f"{key}.npz") as prev:
            old = prev["green"]
        with np.load(DEST / f"{e}.npz") as f:
            new = f["green"]
            counts += [
                len(old),
                sum(f["changed"]),
                sum(f["partial"]),
                (old[:, 7] == 0).sum(),
                ((old[:, 7] == 0) & (new[:, 7] != 0)).sum(),
            ]
            if e % 5 == 3:
                for k in [
                    "fit_front",
                    "fit_left_wrist",
                    "blind_front",
                    "blind_left_wrist",
                ]:
                    rows = f[k][f["partial"]]
                    stats.setdefault(k, []).extend(np.c_[rows, np.full(len(rows), e)])

        def trace(x):
            return np.c_[x[:, :3] * 1000, x[:, 7]]

        g["traces"] = np.c_[trace(old), trace(new)].round(3).tolist()
        g["views"] = {}
        for c in cams[:2]:
            v = c[0]
            raw = get("sort", e, v)
            views = g["views"][v] = []
            a, b = [projection(x, c, "sort", frames) for x in (old, new)]
            for j, i in enumerate(frames):
                mask = raw[i][2][1] if raw[i][2] else []
                outline = hull(b[j])
                views.append(
                    [
                        hull(a[j]),
                        outline,
                        mask,
                        raw[i][0],
                        list(segments(outline, mask, 3 if v == "front" else 12)),
                    ]
                )
        (DEST / f"series/{key}.js").write_text(
            "display(" + json.dumps(data, allow_nan=False, separators=(",", ":")) + ")"
        )
        if e in (8, 53):
            i = {8: 252, 53: 205}[e]
            print(e, old[i, 7], new[i, 7])
            images.extend(
                [
                    header(
                        f"Sort {e}    /    frame {i}        Top before                         Top trial                                           Left wrist before                             Left wrist trial"
                    ),
                    np.hstack(
                        [
                            tile(e, i, v, view[data["frames"].index(i)], after)
                            for v, view in g["views"].items()
                            for after in [False, True]
                        ]
                    ),
                ]
            )
    cv2.imwrite(
        str(DEST / "comparison.png"),
        np.vstack(
            [
                *images,
                header(
                    "Orange = previous pose      |      Cyan = trial      |      Solid cyan near color contour, dashed elsewhere      |      Both trial poses remain uncertain"
                ),
            ]
        ),
    )
    (DEST / "catalog.js").write_text("const catalog=" + json.dumps(catalog))
    (DEST / "index.html").write_text(
        Path(__file__).with_name("viewer.html").read_text()
    )
    summary = {k: paired(np.array(rows), 0) for k, rows in stats.items()}
    summary.update(
        dict(
            zip(
                ["frames", "changed", "partial", "old_A", "withdrawn_A"],
                counts.tolist(),
                strict=True,
            )
        )
    )
    (DEST / "metrics.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
