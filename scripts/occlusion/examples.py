"""Draw the 3D hypotheses on the unmodified source frames at sensor times."""

import json

import cv2
import numpy as np

from .frames import path
from .masks import OUT


def scene(e, i):
    a = json.loads((OUT / f"series/sort-{e}.js").read_text()[8:-1])
    j = a["frames"].index(i)
    target = a["objects"]["green"]
    row = []
    for v in ["front", "left_wrist"]:
        im = cv2.imread(str(path("sort", e, i, v)))
        before, after, _, _repeated = target["views"][v][j]
        for k, poly in enumerate([before, after]):
            b = im.copy()
            color = [(18, 132, 255), (255, 233, 0)][k]
            if poly:
                cv2.polylines(
                    b, [np.rint(poly).astype("int32")], True, color, 3, cv2.LINE_AA
                )
            if v == "front":
                center = np.rint(np.median(np.array(before + after), axis=0)).astype(
                    int
                )
                x, y = np.clip(center - [120, 90], [0, 0], [400, 300])
                b = b[y : y + 180, x : x + 240]
            tile = np.full((278, 320, 3), (36, 39, 32), np.uint8)
            tile[38:] = cv2.resize(b, (320, 240), interpolation=cv2.INTER_AREA)
            label = ("Top" if v == "front" else "Wrist") + (
                " before" if k == 0 else " after"
            )
            grade = "ABCD"[int(target["traces"][i][3 + 4 * k])]
            cv2.putText(
                tile, f"{label}   {grade}", (10, 25), 0, 0.57, color, 1, cv2.LINE_AA
            )
            row.append(tile)
    return np.hstack(row)


if __name__ == "__main__":
    cv2.imwrite(
        str(OUT / "examples.jpg"),
        np.vstack([scene(8, 252), scene(23, 244), scene(53, 205)]),
        [cv2.IMWRITE_JPEG_QUALITY, 96],
    )
