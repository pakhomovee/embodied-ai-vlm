"""Color visibility diagnostics on recorded exposures, outside the controller.

Only the four color intervals are borrowed from Luca. The actual rendered
body identifiers provide independent coverage masks for this audit. Neither
the masks nor the statistics are policy inputs. No scan is inserted.
"""

import argparse
import gc
import json
import os
from collections import Counter
from pathlib import Path

import cv2 as cv
import numpy as np

from evidence import dumps, sha256
from film import display, read
from params import COLORS
from vision import corrupt

# OpenCV hue is cyclic over 0..179. Endpoints are inclusive.
HSV = {
    "blue": (((98, 128),), 100, 30),
    "green": (((45, 90),), 75, 30),
    "red": (((168, 179), (0, 8)), 120, 40),
    "yellow": (((16, 34),), 130, 60),
}


def votes(rgb):
    h, s, v = np.moveaxis(cv.cvtColor(rgb, cv.COLOR_RGB2HSV), 2, 0)
    labels = np.zeros(h.shape, np.uint8)
    for label, name in enumerate(COLORS, 1):
        spans, smin, vmin = HSV[name]
        inside = np.logical_or.reduce([(h >= a) & (h <= b) for a, b in spans])
        labels[inside & (s >= smin) & (v >= vmin)] = label
    return labels


def assess(s, name, raw, small, params):
    ids = s.views[name].get_picture("Segmentation")[:, :, 1].copy()
    if name == "wrist":
        ids = cv.remap(
            ids.astype(np.float32), s.warp, None, cv.INTER_NEAREST, borderMode=cv.BORDER_REPLICATE
        )
    before = votes(raw)
    after = votes(small)
    readings = []
    for i, b in enumerate(s.cubes):
        actual = (params.colors + params.target)[i]
        idx = COLORS.index(actual) + 1
        mask = ids == b.per_scene_id
        source_count = int(mask.sum())
        reduced = mask.astype(np.float32)
        if name == "phone":
            reduced = cv.resize(reduced, (640, 480), interpolation=cv.INTER_LINEAR)
        reduced = cv.resize(reduced, (192, 144), interpolation=cv.INTER_AREA)
        pure = reduced >= 0.70
        n = int(pure.sum())
        readings.append(
            dict(
                body=i,
                role="supply" if i < 8 else "reference",
                color=actual,
                pixels=source_count,
                raw_hits=int((before[mask] == idx).sum()),
                area=float(reduced.sum()),
                pure_pixels=n,
                matches=int((after[pure] == idx).sum()),
                other=int(((after[pure] != idx) & (after[pure] != 0)).sum()),
            )
        )
    return readings


def frame_indices(c):
    closing = np.flatnonzero(c["phase"] == b"close")
    releasing = np.flatnonzero(c["phase"] == b"release")
    if not len(closing) or not len(releasing):
        raise ValueError("missing pick or placement")
    return sorted({0, int(closing[0]), int(releasing[0]), int(releasing[-1]), len(c) - 4})


def one(file, out):
    data, p, s = read(file)
    meta = json.loads(str(data["description"]))
    q = data["q"]
    poses = data["poses"]
    results = []
    for k in frame_indices(data["controls"]):
        # A pose sampled at control k is exposed at tick 120+8k and
        # delivered at tick 133+8k to the next eligible observation.
        tick = 120 + 8 * k
        display(s, q[k], poses[k])
        pair = []
        for name in ("phone", "wrist"):
            raw = s.render(name)
            small = corrupt(raw, p.appearance, name, meta["noise_seed"], tick)
            readings = assess(s, name, raw, small, p)
            results.append(
                dict(
                    view=name,
                    control=k + 2,
                    exposure_tick=tick,
                    delivery_tick=tick + 13,
                    measurements=readings,
                )
            )
            pair.append(small)
        cv.imwrite(str(out / f"{file.stem}-{k:05d}.png"), np.hstack(pair)[:, :, ::-1])
    del s
    gc.collect()
    return dict(trace=file.name, shape=list(map(len, p.wall)), wall=p.wall, frames=results)


def summary(rows):
    count = Counter()
    for r in rows:
        count["episodes"] += 1
        count["pairs"] += len(r["frames"]) // 2
        walls = set()
        seen = set()
        passed = set()
        before = set()
        for f in r["frames"]:
            for body in f["measurements"]:
                if body["body"] < 8:
                    continue
                b = body["body"]
                walls.add(b)
                if body["pure_pixels"] >= 6:
                    seen.add(b)
                    if body["matches"] >= 0.25 * body["pure_pixels"]:
                        passed.add(b)
                if body["pixels"] >= 240 and body["raw_hits"] >= 0.25 * body["pixels"]:
                    before.add(b)
        count["reference_cells"] += len(walls)
        count["geometrically_seen"] += len(seen)
        count["raw_hsv"] += len(before)
        count["sample_hsv"] += len(passed)
        count["all_seen"] += walls == seen
        count["all_hsv"] += walls == passed
    return dict(count)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("panel")
    cli.add_argument("name")
    cli.add_argument("-n", type=int, default=10)
    opts = cli.parse_args()
    f = Path(os.environ["WALL_RUN"]) / "panel" / opts.panel
    out = Path(os.environ["WALL_RUN"]) / "diagnostics" / opts.name
    out.mkdir(exist_ok=False)
    records = sorted(
        map(json.loads, (f / "results.jsonl").read_text().splitlines()), key=lambda r: r["idx"]
    )
    logged = []
    with (out / "visibility.jsonl").open("x") as log:
        for r in records[: opts.n]:
            path = f / r["trace"]
            assert sha256(path) == r["sha256"]
            row = one(path, out)
            log.write(dumps(row) + "\n")
            log.flush()
            logged.append(row)
            if len(logged) % 5 == 0:
                print(summary(logged))
    (out / "summary.json").write_text(dumps(summary(logged)))
