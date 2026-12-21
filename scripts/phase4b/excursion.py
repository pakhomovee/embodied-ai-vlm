"""One-sided top silhouette constraint. Occlusion can remove, but cannot add, pixels."""

import json

import cv2
import numpy as np

from scripts.geometry_fit import pixels
from scripts.geometry_samples import events, frame
from scripts.phase4.benchmark import split, summary
from scripts.phase4.physics import TICKS

from .measure import dump
from .regression import candidate
from .track import OUT, TRACK, r


def project(path, role, cam, idx):
    with np.load(path) as a:
        k = json.loads(str(a["meta"]))["roles"].index(role)
        q = a["cube"][:, k]
    t = np.clip(8 * (idx + r.timing("sort")["front"]), 0, len(q) - 1)
    lo = t.astype(int)
    hi = np.minimum(lo + 1, len(q) - 1)
    u, v = q[lo, :7], q[hi, :7].copy()
    v[(u[:, 3:] * v[:, 3:]).sum(1) < 0, 3:] *= -1
    x = u + (v - u) * (t - lo)[:, None]
    xyz = 1000 * x[:, :3, None].transpose(0, 2, 1) + r.VERTICES @ r.matrix(
        x[:, 3:]
    ).transpose(0, 2, 1)
    eye = cam[1][0]
    return pixels(
        eye + (xyz - eye) * ((15 - eye[2]) / (xyz[:, :, 2:] - eye[2])), cam[-1][0]
    )


def main():
    dataset = []
    tiles = []
    ev = events()
    for e in range(100):
        cam = r.cameras("sort", e, "unified")[0][0]
        raw = r.read("sort", e, "front")
        for s, role in [("left", "green"), ("right", "red")]:
            if ("sort", e, s) not in ev:
                continue
            end = ev["sort", e, s][0]
            idx = np.arange(max(12, end - 90), end)
            floor = np.load(TRACK / f"sort-{e}.npz")[role + "_floor"]
            hits = [row[2 if s == "left" else 1] for row in raw]
            initial = [
                (np.array(h[2]) @ r.DIR).max(0)
                for i, h in enumerate(hits[:12])
                if h is not None and floor[i, 5]
            ]
            if len(initial) < 3:
                continue
            anchor = np.median(initial, 0)
            paths = [TICKS / f"sort-{e}-3b-base.npz", candidate("sort", e)]
            projections = [project(f, role, cam, idx) for f in paths]
            for j, i in enumerate(idx):
                h = hits[i]
                if raw[i][0] or h is None or h[0] < 150 or len(h[2]) < 3:
                    continue
                hull = np.array(h[2])
                seen = (hull @ r.DIR).max(0)

                def excess(ref, seen=seen):
                    return float(max(0, (seen - ref).max()))

                errors = [excess((x[j] @ r.DIR).max(0)) for x in projections]
                dataset.append(
                    {
                        "episode": e,
                        "frame": int(i),
                        "side": s,
                        "split": split(e),
                        "area_px": h[0],
                        "excursion": excess(anchor),
                        "base": errors[0],
                        "trial": errors[1],
                    }
                )
                if e == 8 and s == "left" and i in (end - 24, end - 18, end - 12):
                    im = cv2.imread(str(frame("sort", e, "front", i)))
                    for poly, color in [
                        (np.array(hits[0][2]), (210, 210, 210)),
                        (projections[0][j], (30, 140, 245)),
                        (projections[1][j], (230, 70, 160)),
                        (hull, (35, 225, 75)),
                    ]:
                        cv2.polylines(
                            im,
                            [cv2.convexHull(np.rint(poly).astype("int32"))],
                            True,
                            color,
                            1,
                            cv2.LINE_AA,
                        )
                    crop = cv2.resize(im[30:270, 240:480], (380, 380))
                    cv2.putText(
                        crop,
                        f"Frame {i}",
                        (8, 28),
                        0,
                        0.65,
                        (35, 35, 35),
                        2,
                        cv2.LINE_AA,
                    )
                    tiles.append(crop)
    dump("visible_excursion", dataset)
    if tiles:
        cv2.imwrite(str(OUT / "sort8.jpg"), np.hstack(tiles))
    result = {}
    for s in ["left", "right"]:
        observed = {}
        for e in range(100):
            a = [v for v in dataset if v["side"] == s and v["episode"] == e]
            b = [v for v in a if v["excursion"] > 10]
            if any(
                y["frame"] - x["frame"] <= 5 for x, y in zip(b, b[2:], strict=False)
            ):
                observed[e] = {
                    k: summary([v[k] for v in b])
                    for k in ["excursion", "base", "trial"]
                }
        result[s] = observed
        print(s, list(observed), observed.get(8))
    (OUT / "excursion.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
