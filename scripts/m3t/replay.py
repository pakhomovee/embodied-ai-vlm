"""Export calibrated Sort observations, run native M3T, and compare projections."""

import argparse
import hashlib
import itertools
import json
import os
import subprocess
from pathlib import Path

import cv2
import numpy as np

from scripts.geometry_fit import pixels, source_pixels
from scripts.independent.jaw import baseline
from scripts.lift_reset_path import jaws
from scripts.occlusion.frames import path as frame_path
from scripts.stereo.failures import file as failure_path
from scripts.stereo.run import DEST, get, projection, r
from scripts.unified.contact import mesh

OUT = DEST.parent / "m3t"
CASES = [
    (8, 252),
    (53, 205),
    (21, 167),
    (94, 130),
    (92, 242),
    (59, 342),
    (51, 382),
    (53, 320),
    (57, 398),
]
EXPOSED_TOP = {
    (8, 252): [[326, 124], [343, 145], [371, 127]],
    (53, 205): [[519, 174], [498, 183], [466, 215], [483, 235], [513, 222]],
}
SIZE = (640, 480)
CENTER = np.array([320, 240])
FACES = [
    (0, 1, 3, 2),
    (4, 6, 7, 5),
    (0, 4, 5, 1),
    (2, 3, 7, 6),
    (0, 2, 6, 4),
    (1, 5, 7, 3),
]
BOX = np.array([[x, y, z] for x in [-1, 1] for y in [-1, 1] for z in [-1, 1]])


def write_obj(file, vertices, faces):
    with file.open("w") as stream:
        for x, y, z in vertices:
            stream.write(f"v {x} {y} {z}\n")
        for polygon in faces:
            for i in range(1, len(polygon) - 1):
                face = (polygon[0], polygon[i], polygon[i + 1])
                stream.write("f " + " ".join(str(i + 1) for i in face) + "\n")


def pose(rotation, center):
    return np.column_stack([rotation, center])


def rectify_map(camera):
    name, _, axes, focal, lens = camera
    uv = np.moveaxis(np.indices(SIZE, dtype=float), 0, -1).transpose(1, 0, 2)
    ray = (uv - CENTER) / focal
    if name == "front":
        old, delta = lens
        eye = old[0] + delta
        direction = np.dstack([ray, np.ones(ray.shape[:2])]) @ axes[0].T
        native = pixels(eye + direction * ((15 - eye[2]) / direction[..., 2:]), old)
        recovered = r.rebase_rays(
            source_pixels(native, old[2], old[3], old[4]),
            old[1],
            old[0][2],
            delta,
            plane=15,
        )
    else:

        def warp(x):
            return x * (1 + lens * np.minimum((x * x).sum(-1, keepdims=True), 0.25))

        native = warp(ray) * focal + CENTER
        measured = (native - CENTER) / focal
        recovered = measured.copy()
        for _ in range(24):
            recovered = measured / (
                1 + lens * np.minimum((recovered**2).sum(-1, keepdims=True), 0.25)
            )
    valid = ((native >= 1) & (native < np.array(SIZE) - 1)).all(-1)
    error = np.linalg.norm((recovered - ray) * focal, axis=-1)[valid]
    return native.astype("float32"), np.percentile(error, [50, 99]).tolist()


def pack(stream, matrix):
    stream.write(" ".join(f"{value:.10g}" for value in matrix.flat) + "\n")


def original(e, i, name):
    candidate = failure_path(e, i, name)
    if not candidate.exists():
        candidate = frame_path("sort", e, i, name)
    image = cv2.imread(str(candidate))
    if image is None:
        raise FileNotFoundError(candidate)
    return image


def prepare():
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "input").mkdir(exist_ok=True)
    write_obj(OUT / "cube.obj", BOX * 0.015, FACES)
    for name, link in [
        ("fixed", "gripper_link"),
        ("moving", "moving_jaw_so101_v1_link"),
    ]:
        vertices = mesh(link).reshape(-1, 3) / 1000
        unique, index = np.unique(vertices, axis=0, return_inverse=True)
        write_obj(OUT / f"{name}.obj", unique, index.reshape(-1, 3))
    records = []
    errors = {}
    _, _, pivot, axis, _ = jaws()
    lo, gain, bounds = baseline("sort", "left")
    with (OUT / "frames.txt").open("w") as stream:
        for e, i in CASES:
            cams, arms = r.cameras("sort", e, "unified")
            p, rotation, jaw = arms["left"]
            track = np.load(DEST / f"{e}.npz")["green"]
            base = pose(r.matrix(track[i, 3:7]), track[i, :3])
            blocks = []
            for cam in cams[:2]:
                name, eye, axes, focal, _ = cam
                if get("sort", e, name)[i][0]:
                    continue
                dt = r.timing("sort")[name]
                maps, error = rectify_map(cam)
                errors[f"{e}/{name}"] = error
                image = cv2.remap(original(e, i, name), maps, None, cv2.INTER_LINEAR)
                image_path = OUT / "input" / f"{e}-{i}-{name}.png"
                if not cv2.imwrite(str(image_path), image):
                    raise OSError(image_path)
                gripper = pose(r.shift(rotation, dt)[i], r.shift(p, dt)[i])
                u, _, v = np.linalg.svd(gripper[:, :3])
                gripper[:, :3] = u @ v
                moving = pivot.copy()
                angle = lo + gain * np.clip(r.shift(jaw, dt)[i], *bounds)
                moving[:3, :3] = (
                    moving[:3, :3] @ cv2.Rodrigues(axis * np.deg2rad(angle))[0]
                )
                mobile = gripper @ moving
                gripper[:, 3] /= 1000
                mobile[:, 3] /= 1000
                shift = r.shift(track[:, :3], dt)[i] - track[i, :3]
                blocks.append(
                    (
                        image_path,
                        focal,
                        shift,
                        pose(axes[i], eye[i] / 1000),
                        gripper,
                        mobile,
                    )
                )
            variants = [(0, False), (1, False)]
            if track[i, 7] < 2 and i + 1 < len(track) and track[i + 1, 7] == 3:
                variants.append((1, True))
            for occlusion, guard in variants:
                identifier = len(records)
                records.append([e, i, occlusion, len(blocks), guard])
                stream.write(f"{identifier} {len(blocks)} {occlusion}\n")
                pack(stream, base)
                for image_path, focal, shift, *matrices in blocks:
                    if guard and image_path.stem.endswith("-front"):
                        shift = np.zeros(3)
                    stream.write(
                        f"{json.dumps(str(image_path))} {focal} {focal} 320 240 640 480 "
                        + " ".join(map(str, shift))
                        + "\n"
                    )
                    for matrix in matrices:
                        pack(stream, matrix)
    (OUT / "cases.json").write_text(
        json.dumps({"cases": records, "roundtrip_px": errors}, indent=2)
    )


def score(im, points, record, tolerance):
    if record is None or not np.isfinite(points).all():
        return None
    h = cv2.convexHull(points.astype(np.float32)).round().astype(np.int32)
    predicted = np.zeros(im.shape[:2], np.uint8)
    observed = predicted.copy()
    cv2.fillConvexPoly(predicted, h, 1)
    cv2.fillPoly(observed, [np.array(record[1], np.int32)], 1)
    cv2.polylines(predicted, [h], True, 1, tolerance * 2)
    return round(100 * (observed & (1 - predicted)).sum() / observed.sum(), 2)


def report():
    cases = json.loads((OUT / "cases.json").read_text())["cases"]
    results = np.atleast_2d(np.loadtxt(OUT / "results.txt"))
    if len(results) != len(cases) or list(results[:, 0]) != list(range(len(cases))):
        raise ValueError("Incomplete native results")
    rows = []
    gallery = []
    for line, (e, i, occlusion, views, guard) in zip(results, cases, strict=True):
        track = np.load(DEST / f"{e}.npz")["green"]
        native = line[2:].reshape(3, 4)
        after = track.copy()
        guarded = track.copy()
        if guard:
            after[i + 1, :3] = after[i, :3]
            guarded[i + 1, :3] = guarded[i, :3]

        # Apply the correction to adjacent states so both projections use the same
        # baseline exposure displacement the native solver used.
        after[:, :3] += native[:, 3] - track[i, :3]
        after[i, 3:7] = r.quat(native[None, :, :3])[0]
        cams, _ = r.cameras("sort", e, "unified")
        tiles = []
        row = {
            "timing_guard": guard,
            "episode": e,
            "frame": i,
            "occlusion": bool(occlusion),
            "views": views,
            "displacement_mm": round(
                float(np.linalg.norm(native[:, 3] - track[i, :3]) * 1000), 2
            ),
            "information": float(line[1]),
        }
        for cam, tolerance in zip(cams[:2], [3, 12], strict=True):
            view = cam[0]
            raw = get("sort", e, view)[i]
            im = original(e, i, view)
            error = []
            crop = (0, 0, *SIZE)
            if view == "front" and raw[2]:
                contour = np.asarray(raw[2][1])
                center = np.median(contour, axis=0)
                offset = np.clip(center - [144, 108], 0, [352, 264]).astype(int)
                crop = (*offset, 288, 216)
            variants = [
                ("Stereo baseline", track, (20, 145, 255)),
                ("M3T refinement", after, (255, 230, 0)),
            ]
            if guard:
                variants.insert(1, ("Timing guard alone", guarded, (100, 245, 100)))
            for label, x, color in variants:
                uv = projection(x, cam, "sort", np.array([i]))[0]
                error.append(score(im, uv, raw[2], tolerance))
                if view == "front" and (e, i) in EXPOSED_TOP:
                    points = EXPOSED_TOP[e, i]
                    hull = cv2.convexHull(uv.astype("f"))
                    distances = [
                        abs(cv2.pointPolygonTest(hull, tuple(point), True))
                        for a, b in itertools.pairwise(points)
                        for point in np.linspace(a, b, 21)
                    ]
                    row.setdefault("top_traced_edge_median_max_px", []).append(
                        [
                            round(float(np.median(distances)), 2),
                            round(max(distances), 2),
                        ]
                    )
                tile = im.copy()
                if np.isfinite(uv).all():
                    cv2.polylines(
                        tile,
                        [cv2.convexHull(uv.astype("f")).round().astype("i")],
                        True,
                        color,
                        2,
                        cv2.LINE_AA,
                    )
                left, top, width, height = crop
                tile = cv2.resize(
                    tile[top : top + height, left : left + width], (400, 300)
                )
                cv2.rectangle(tile, (0, 0), (400, 26), (24, 25, 26), -1)
                cv2.putText(
                    tile,
                    f"{view} / {label}",
                    (8, 18),
                    0,
                    0.51,
                    (250, 250, 250),
                    1,
                    cv2.LINE_AA,
                )
                tiles.append(tile)
            row[view] = error
        rows.append(row)
        if occlusion:
            suffix = "-guard" if guard else ""
            n = len(tiles) // 2
            filename = f"sort-{e}-{i}{suffix}.jpg"
            description = f"Sort {e}, frame {i}" + (
                " with timing guard" if guard else ""
            )
            gallery.append(
                f'<figure><figcaption>{description}</figcaption><a href="{filename}"><img src="{filename}" alt="{description}"></a></figure>'
            )
            cv2.imwrite(
                str(OUT / filename),
                np.vstack([np.hstack(tiles[:n]), np.hstack(tiles[n:])]),
            )
    (OUT / "metrics.json").write_text(json.dumps(rows, indent=2))
    (OUT / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>M3T Sort comparisons</title>'
        "<style>body{font:16px system-ui;margin:24px;color:#18242b;background:#f5f7f8}"
        "main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,520px),1fr));gap:20px}"
        "figure{margin:0}figcaption{font-weight:600;margin-bottom:8px}img{width:100%;height:auto}</style>"
        "<h1>M3T Sort comparisons</h1><p>Orange is the stereo baseline. Cyan is M3T. "
        "Green shows the timing guard alone. Each comparison puts the top camera above the left wrist.</p>"
        "<main>" + "".join(gallery) + "</main>"
    )
    files = [
        OUT / name
        for name in ("frames.txt", "results.txt", "cube.obj", "fixed.obj", "moving.obj")
    ]
    files.append(Path("configs/unified/sort.yaml"))
    (OUT / "hashes.json").write_text(
        json.dumps(
            {
                file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                for file in files
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "run", "report"])
    parser.add_argument("--binary", type=Path, default=OUT / "build" / "sort_m3t")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare()
    elif args.stage == "run":
        subprocess.run(
            [
                args.binary,
                *(
                    OUT / name
                    for name in (
                        "cube.obj",
                        "fixed.obj",
                        "moving.obj",
                        "region.bin",
                        "frames.txt",
                        "results.txt",
                    )
                ),
            ],
            check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"},
        )
    else:
        report()
