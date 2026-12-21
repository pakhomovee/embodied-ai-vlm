"""Cross-check projections against direct color transitions in sample images."""

import json

import cv2
import numpy as np

from .frames import path
from .masks import OUT, ROOT
from .report import paired


def intersect(poly, x):
    if not poly:
        return np.nan
    a = np.asarray(poly)
    b = np.roll(a, 1, axis=0)
    mask = (a[:, 0] <= x) != (b[:, 0] <= x)
    u, v = a[mask], b[mask]
    return np.min(
        u[:, 1] + (x - u[:, 0]) * (v[:, 1] - u[:, 1]) / (v[:, 0] - u[:, 0]),
        initial=np.inf,
    )


def transitions(im):
    b, g, r = cv2.split(im.astype("f"))
    chroma = cv2.GaussianBlur(g - 0.5 * (r + b), (7, 7), 1.6)
    for x in range(80, 600, 40):
        v = np.median(chroma[:, x - 5 : x + 6], 1)
        # First sustained rise from neutral background to green. Skip gradual,
        # ambiguous or clipped boundaries. No predicted locations steer the search.
        dv = v[16:] - v[:-16]
        ids = np.flatnonzero((dv > 20) & (v[16:] > 26) & (v[:-16] < 14))
        if not len(ids):
            continue
        i = ids[0]
        if (
            i < 16
            or i > 415
            or np.median(v[i + 16 : i + 44]) < 25
            or np.percentile(v[:i], 95) > 16
        ):
            continue
        j = np.argmax(dv[i : i + 14]) + i
        yield x, j + 8


def main():
    rows = []
    missing = [0, 0]
    for e in range(3, 100, 5):
        d = json.loads((OUT / f"series/sort-{e}.js").read_text()[8:-1])
        g = d["objects"]["green"]
        for i, (a, b, _, repeat) in zip(
            d["frames"], g["views"]["left_wrist"], strict=True
        ):
            if repeat or abs(i - g["start"]) > 42:
                continue
            image = cv2.imread(str(path("sort", e, i, "left_wrist")))
            pairs = []
            for x, y in transitions(image):
                err = np.abs(np.array([intersect(poly, x) for poly in (a, b)]) - y)
                if np.isfinite(err).all():
                    pairs.append(err)
                for k in (0, 1):
                    missing[k] += int(not np.isfinite(err[k]))
            if len(pairs) >= 3:
                rows.append([*np.median(pairs, 0), i, e])
    result = {
        "paired": paired(np.array(rows), 0),
        "missing_columns": missing,
        "frames": rows,
    }
    print(result["paired"], missing)
    (ROOT / "experiments/records/occlusion-edge.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
