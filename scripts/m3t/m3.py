"""Replay redetection, recovery and guarded M3T updates on the difficult Sort cases."""

import json
import os
import subprocess

import cv2
import numpy as np

from scripts.stereo.run import DEST, get

from . import recover
from .replay import CASES, OUT, SIZE, original, pack, pose, projection, r

RESULT = OUT / "m3"


def ranked(candidates, views):
    scored = [(x, recover.measure(x, views)) for x in candidates if recover.physical(x)]
    return sorted(scored, key=lambda pair: recover.objective(pair[1]))


def select_seeds(views, baseline, track, frame, wrist):
    proposals = recover.seeds(views, wrist)
    seeded = recover.fit_candidates(views, proposals)
    temporal = []
    for distance in [1, 2, 4, 8]:
        for index in [frame - distance, frame + distance]:
            if 0 <= index < len(track) and track[index, 7] < 2:
                temporal.append(
                    (
                        f"neighbor {index}",
                        track[index, :3] * 1000,
                        r.matrix(track[index, 3:7]),
                    )
                )
    initial = ranked(
        [
            baseline,
            *proposals,
            *seeded,
            *temporal,
            *recover.fit_candidates(views, temporal),
        ],
        views,
    )
    chosen = []
    for candidate, scores in initial:
        if all(
            np.linalg.norm(candidate[1] - other[1]) > 1.5
            or r.angle(candidate[2].T @ other[2]) > 0.12
            for other, _ in chosen
        ):
            chosen.append((candidate, scores))
        if len(chosen) == 5:
            break
    return chosen, len(initial)


def native_blocks():
    """Reuse the M2 calibrated replay images and robot transforms."""
    ids = json.loads((OUT / "cases.json").read_text())["cases"]
    lines = iter((OUT / "frames.txt").read_text().splitlines())
    blocks = {}
    for e, frame, occlusion, count, guard in ids:
        next(lines)
        next(lines)
        views = [tuple(next(lines) for _ in range(4)) for _ in range(count)]
        if occlusion and not guard:
            names = [
                "left_wrist"
                if line[0].split('"')[1].endswith("-left_wrist.png")
                else "front"
                for line in views
            ]
            blocks[e, frame] = dict(zip(names, views, strict=True))
    return blocks


def make_tile(image, uv, crop, label, color):
    image = image.copy()
    if np.isfinite(uv).all():
        hull = cv2.convexHull(uv.astype("f")).round().astype("i")
        cv2.polylines(image, [hull], True, color, 2, cv2.LINE_AA)
    x, y, w, h = crop
    image = cv2.resize(image[y : y + h, x : x + w], (400, 300))
    cv2.rectangle(image, (0, 0), (400, 26), (24, 25, 26), -1)
    cv2.putText(image, label, (8, 18), 0, 0.51, (250, 250, 250), 1, cv2.LINE_AA)
    return image


def run(report_only=False):
    RESULT.mkdir(exist_ok=True)
    records, items = [], []
    cached = native_blocks()
    with (RESULT / "frames.txt").open("w") as stream:
        for episode, frame in CASES:
            cams, arms = r.cameras("sort", episode, "unified")
            cams = cams[:2]
            track = np.load(DEST / f"{episode}.npz")["green"]
            images = [original(episode, frame, cam[0]) for cam in cams]
            raw = [get("sort", episode, cam[0])[frame] for cam in cams]
            views = recover.make_views(
                cams, arms["left"], track, frame, images, [a[0] for a in raw]
            )
            base = (
                "stereo + timing guard",
                track[frame, :3] * 1000,
                r.matrix(track[frame, 3:7]),
            )
            if len(views) < 2:
                items.append((episode, frame, cams, images, track, views, base, [], 0))
                continue
            candidates, count = select_seeds(
                views, base, track, frame, arms["left"][1][frame]
            )
            pending = []
            for candidate, scores in candidates:
                _, center, rotation = candidate
                identifier = len(records)
                records.append(identifier)
                pending.append((identifier, candidate, scores))
                stream.write(f"{identifier} {len(views)} 1\n")
                pack(stream, pose(rotation, center / 1000))
                for view in views:
                    header, *matrices = cached[episode, frame][view.camera[0]]
                    header = header.rsplit(" ", 3)[0]
                    stream.write(
                        header + " " + " ".join(map(str, view.shift / 1000)) + "\n"
                    )
                    stream.write("\n".join(matrices) + "\n")
            items.append(
                (episode, frame, cams, images, track, views, base, pending, count)
            )
    if not report_only:
        subprocess.run(
            [
                OUT / "build" / "sort_m3t",
                *(
                    OUT / name
                    for name in ("cube.obj", "fixed.obj", "moving.obj", "region.bin")
                ),
                RESULT / "frames.txt",
                RESULT / "results.txt",
            ],
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
    native = np.atleast_2d(np.loadtxt(RESULT / "results.txt"))
    if native[:, 0].tolist() != records or not np.isfinite(native).all():
        raise ValueError("Incomplete native M3 output")
    report(items, native)


def screen_view(scores):
    return scores[0] <= 10 and scores[1] <= 2


def report(items, native):
    rows = []
    for episode, frame, cams, images, track, views, base, pending, count in items:
        before = recover.measure(base, views)
        usable = [(base, before)] if recover.physical(base) else []
        trials = []
        for index, candidate, seed_score in pending:
            result = native[index, 2:].reshape(3, 4)
            updated = (candidate[0] + " + M3T", result[:, 3] * 1000, result[:, :3])
            score = recover.measure(updated, views)
            accepted = recover.physical(updated) and recover.accepts(seed_score, score)
            trials.append(
                {
                    "seed": candidate[0],
                    "before": seed_score.tolist(),
                    "after": score.tolist(),
                    "accepted": bool(accepted),
                }
            )
            usable.append((candidate, seed_score))
            if accepted:
                usable.append((updated, score))
        # Preserve a well-aligned view even during recovery. Corrections can
        # only trade evidence when the baseline already failed both views.
        eligible = [
            (x, s)
            for x, s in usable
            if len(views) == 2
            and ((before[:, 0] > 10) | (s[:, 0] <= before[:, 0] + 0.75)).all()
            and ((before[:, 0] > 10) | (s[:, 1] <= before[:, 1] + 0.25)).all()
        ]
        best, after = min(
            eligible,
            key=lambda pair: recover.objective(pair[1]),
            default=(base, before),
        )
        screened = bool(
            len(views) == 2
            and all(screen_view(s) for s in after)
            and recover.physical(best)
        )
        row = {
            "episode": episode,
            "frame": frame,
            "source": best[0],
            "proposal_count": count,
            "projection_screen_pass": screened,
            "position_m": (best[1] / 1000).tolist(),
            "quaternion_wxyz": r.quat(best[2][None])[0].tolist(),
            "trials": trials,
            "views": {},
        }
        tiles = []
        for cam, image in zip(cams, images, strict=True):
            name = cam[0]
            prev = projection(track, cam, "sort", np.array([frame]))[0]
            detected = next(
                ((j, v) for j, v in enumerate(views) if v.camera[0] == name), None
            )
            crop = (0, 0, *SIZE)
            if detected is None:
                new = np.full((8, 2), np.nan)
                row["views"][name] = None
            else:
                j, view = detected
                new = recover.projected(best, view)
                delta = (
                    r.shift(track[:, :3], r.timing("sort")[name])[frame]
                    - track[frame, :3]
                )
                old_score = recover.measure(
                    base,
                    [
                        recover.View(
                            view.camera,
                            image,
                            view.observation,
                            delta * 1000,
                            view.constraints,
                        )
                    ],
                )[0]
                row["views"][name] = {
                    "baseline": old_score.tolist(),
                    "guarded": before[j].tolist(),
                    "m3": after[j].tolist(),
                }
                if name == "front":
                    center = np.median(view.observation[1], axis=0)
                    x, y = np.clip(center - [144, 108], 0, [352, 264]).astype(int)
                    crop = (x, y, 288, 216)
            tiles.extend(
                [
                    make_tile(
                        image, prev, crop, f"{name} / Stereo baseline", (20, 145, 255)
                    ),
                    make_tile(
                        image,
                        new,
                        crop,
                        f"{name} / M3 {'pass' if screened else 'unresolved'}",
                        (255, 230, 0),
                    ),
                ]
            )
        cv2.imwrite(
            str(RESULT / f"sort-{episode}-{frame}.jpg"),
            np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]),
        )
        rows.append(row)
    (RESULT / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    baseline_passes = sum(
        all(
            view is not None and screen_view(view["baseline"])
            for view in row["views"].values()
        )
        for row in rows
    )
    summary = {
        "sample": "Previously inspected difficult Sort-left green cube frames",
        "frames": len(rows),
        "baseline_projection_passes": baseline_passes,
        "m3_projection_passes": sum(row["projection_screen_pass"] for row in rows),
        "native_updates_tried": sum(len(row["trials"]) for row in rows),
        "native_updates_accepted_per_seed": sum(
            t["accepted"] for row in rows for t in row["trials"]
        ),
        "native_updates_selected": sum(
            row["source"].endswith(" + M3T") for row in rows
        ),
        "real_3mm_target": "unverified: independent metric ground truth unavailable",
    }
    (RESULT / "summary.json").write_text(json.dumps(summary, indent=2))

    gallery = "".join(
        f"<figure><figcaption>Sort {a['episode']}, frame {a['frame']} · {a['source']}</figcaption>"
        f'<a href="sort-{a["episode"]}-{a["frame"]}.jpg"><img src="sort-{a["episode"]}-{a["frame"]}.jpg" alt="Before and after"></a></figure>'
        for a in rows
    )
    (RESULT / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>M3 cube recovery</title>'
        "<style>body{font:16px system-ui;margin:24px;color:#18242b;background:#f5f7f8}"
        "main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:20px}"
        "figure{margin:0}figcaption{font-weight:600;margin-bottom:8px}img{width:100%;height:auto}</style>"
        "<h1>Cube redetection and recovery</h1><p>Orange is the stereo baseline. Cyan is the selected M3 pose. "
        "Overhead is above left wrist. An unresolved frame remains in the denominator.</p>"
        "<main>" + gallery + "</main>"
    )


if __name__ == "__main__":
    run()
