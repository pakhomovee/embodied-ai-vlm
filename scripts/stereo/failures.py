"""Find visible green pixels incompatible with the latest trial cube projection."""

import csv
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from scripts.demo_frame_reuse import jobs

from .run import DEST, get, projection, r

OUT = DEST / "failures"
VIEWS = ["front", "left_wrist"]


def scan():
    rows = []
    for e in range(100):
        cams, _ = r.cameras("sort", e, "unified")
        with np.load(DEST / f"{e}.npz") as f:
            x = f["green"]
        for j, c in enumerate(cams[:2]):
            assert c[0] == VIEWS[j]
            raw = get("sort", e, c[0])
            for i, uv in enumerate(projection(x, c, "sort", np.arange(len(x)))):
                a = raw[i][2]
                if (
                    raw[i][0]
                    or not a
                    or a[0] < (360, 3000)[j]
                    or not np.isfinite(uv).all()
                ):
                    continue
                pts = np.array(a[1], np.int32)
                u, v, w, h = cv2.boundingRect(pts)
                mask = np.zeros((h, w), np.uint8)
                cv2.fillPoly(mask, [pts - [u, v]], 1)
                poly = cv2.convexHull(uv.astype("f"))[:, 0]
                inside = np.zeros_like(mask)
                p = np.int32(np.rint(poly - [u, v]))
                cv2.fillConvexPoly(inside, p, 1)
                err = 1 - (mask * inside).sum() / mask.sum()
                cv2.polylines(inside, [p], True, 1, [6, 24][j])
                miss = 1 - (mask * inside).sum() / mask.sum()
                rows.append(
                    {
                        "episode": e,
                        "frame": i,
                        "camera": c[0],
                        "grade": "ABCD"[int(x[i, 7])],
                        "area": int(a[0]),
                        "outside_pct": round(100 * err, 2),
                        "beyond_margin_pct": round(100 * miss, 2),
                    }
                )
    rows.sort(key=lambda d: -d["beyond_margin_pct"])
    with (OUT / "ranked.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def file(e, i, v):
    return OUT / f"{e}-{i}-{v}.png"


def decode(job, selected):
    _, v, path, segs = job
    if v not in VIEWS:
        return
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    for e, lo, hi in segs:
        for i in range(hi - lo):
            if not cap.grab():
                raise RuntimeError(path)
            if (e, i) in selected:
                ok, im = cap.retrieve()
                assert ok and cv2.imwrite(str(file(e, i, v)), im)
    cap.release()


def extract(selected):
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda job: decode(job, selected), jobs("sort")))


def tile(e, i, width=200, current=False):
    cams, _ = r.cameras("sort", e, "unified")
    x = np.load(DEST / f"{e}.npz")["green"]
    if current:
        x[i + 1] = x[i]
    imgs = []
    for j, c in enumerate(cams[:2]):
        im = cv2.imread(str(file(e, i, c[0])))
        uv = projection(x, c, "sort", np.array([i]))[0]
        if np.isfinite(uv).all():
            poly = cv2.convexHull(uv.astype("f"))[:, 0]
            cv2.polylines(
                im,
                [np.int32(poly.round())],
                True,
                (255, 225, 0),
                1 + j * 2,
                cv2.LINE_AA,
            )
        a = get("sort", e, c[0])[i][2]
        if not j and a:
            center = np.mean(a[2], axis=0)
            left, top = np.clip(center - [110, 82], 0, [420, 316]).astype(int)
            im = im[top : top + 164, left : left + 220]
        imgs.append(cv2.resize(im, (width, width * 3 // 4)))
    band = np.full((26, 2 * width, 3), 32, np.uint8)
    label = f"Sort {e}    frame {i}    {'ABCD'[int(x[i, 7])]}"
    cv2.putText(band, label, (7, 19), 0, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([band, np.hstack(imgs)])


def preview():
    pairs = sorted(
        tuple(map(int, p.stem.split("-")[:2])) for p in OUT.glob("*-front.png")
    )
    tiles = [tile(*a, 160) for a in pairs]
    while len(tiles) % 4:
        tiles.append(tiles[-1] * 0)
    cv2.imwrite(
        str(OUT / "preview.jpg"),
        np.vstack([np.hstack(tiles[k : k + 4]) for k in range(0, len(tiles), 4)]),
    )


def gallery():
    def pair(e, i):
        return tile(e, i, 300)

    cases = [(21, 167), (94, 130), (92, 242), (59, 342), (51, 382), (53, 320)]
    cv2.imwrite(
        str(OUT / "examples.png"),
        np.vstack(
            [
                np.hstack([pair(*a) for a in cases[i : i + 2]])
                for i in range(0, len(cases), 2)
            ]
        ),
    )
    cv2.imwrite(
        str(OUT / "jump.png"),
        np.hstack([tile(92, i, 310)[:, :310] for i in range(241, 244)]),
    )
    cv2.imwrite(
        str(OUT / "timing.png"),
        np.vstack(
            [
                np.hstack([tile(e, i, 300, flag)[:, :300] for flag in [False, True]])
                for e, i in [(51, 382), (53, 320), (57, 398)]
            ]
        ),
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    rows = scan()
    selected = set()
    for v in VIEWS:
        for grades in ["AB", "CD"]:
            seen = set()
            for row in rows:
                e = row["episode"]
                if row["camera"] == v and row["grade"] in grades and e not in seen:
                    selected.add((e, row["frame"]))
                    seen.add(e)
                    if len(seen) == 10:
                        break
    print(sorted(selected), flush=True)
    selected.update(
        {
            (94, 130),
            (81, 157),
            (21, 161),
            (92, 241),
            (92, 243),
            (51, 383),
            (53, 321),
            (57, 399),
        }
    )
    extract(selected)
    preview()
    gallery()
