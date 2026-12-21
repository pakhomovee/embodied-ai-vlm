"""Empirical, nonrectangular tape edge maps from development overhead images only."""

import cv2
import numpy as np

from scripts.geometry_fit import pixels, top
from scripts.geometry_samples import OFFSETS, events, frame
from scripts.paired_arm.common import TASKS, sides

from .archive import OUT, r


def atlas(t, episodes):
    # 1 mm cells. Preserve both physical edges and real curvature.
    frames = [
        cv2.imread(str(frame(t, i, "front", 0)), 0)
        for i in episodes
        if i % 5 not in (1, 3)
    ]
    background = np.median(np.stack(frames), 0).astype("uint8")
    cam = top(t, episodes[0] < 49)
    y, x = np.indices((601, 501))
    xyz = np.stack([x, y, x * 0], -1)
    origin = (
        cam[0]
        + np.array(r.cfg(t, "wrist_fit")["cameras"]["front_viewpoint_delta_m"]) * 1000
    )
    xyz = origin + (xyz - origin) * ((15 - origin[2]) / -origin[2])
    uv = pixels(xyz, cam).astype("f")
    mask = (
        cv2.remap(
            background,
            uv,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )
        < 85
    )
    edges = np.zeros_like(mask, np.uint8)
    widths = []
    for a, b in [(mask, edges), (mask.T, edges.T)]:
        for i, row in enumerate(a):
            p = np.flatnonzero(np.diff(np.r_[False, row, False]))
            for l, h in p.reshape(-1, 2):
                if 12 <= h - l <= 22 and l > 0 and h < len(row):
                    b[i, [l, h - 1]] = 1
                    widths.append(h - l)
    _count, labels, stats, _ = cv2.connectedComponentsWithStats(edges)
    keep = stats[:, 4] >= 40
    keep[0] = False
    edges = keep[labels].astype(np.uint8)
    return edges, np.percentile(widths, [10, 50, 90])


def main():
    ev = events()
    for t in TASKS:
        for eps in (
            [range(49), range(49, 100)]
            if t == "sort"
            else [range(50 if t == "lift" else 100)]
        ):
            edges, widths = atlas(t, eps)
            np.savez_compressed(
                OUT / f"tape-{t}-{eps[0]}.npz", edges=edges, widths=widths
            )
            print(t, eps[0], edges.sum(), widths, flush=True)
            for s in sides(t):
                rows = []
                v = s + "_wrist" if t == "sort" else "wrist"
                for e in eps:
                    if (t, e, s) not in ev:
                        continue
                    start = ev[t, e, s][0]
                    repeat = r.read(t, e, v)
                    for d in OFFSETS:
                        i = start + d
                        if i < 0 or i >= len(repeat) or repeat[i][0]:
                            continue
                        path = frame(t, e, v, i)
                        if not path.exists():
                            continue
                        im = cv2.imread(str(path))
                        dark = ((im.max(2) < 88) & (np.ptp(im, 2) < 40)).astype("uint8")
                        lines = cv2.HoughLinesP(
                            cv2.Canny(dark * 255, 40, 120),
                            1,
                            np.pi / 180,
                            40,
                            minLineLength=65,
                            maxLineGap=7,
                        )
                        if lines is None:
                            continue
                        for l in lines.reshape(-1, 4):
                            if l[1] > 350 or l[3] > 350:
                                continue
                            rows.append([e, i, *l])
                np.save(OUT / f"lines-{t}-{eps[0]}-{s}.npy", np.array(rows))


if __name__ == "__main__":
    main()
