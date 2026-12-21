"""Align a frozen sparse model to table coordinates and localize excluded phone views."""

import argparse
import json
import sqlite3
import subprocess
from pathlib import Path

import cv2
import numpy as np

from scripts.bake_station_table import ANNOTATIONS, anchors
from scripts.reconstruct_station import ROOT, STATIONS
from so101.simulator.setup import default_station


def fit_similarity(source, target):
    """Return scale, proper rotation and translation mapping source to target."""
    a = source - source.mean(0)
    b = target - target.mean(0)
    u, values, vt = np.linalg.svd(b.T @ a)
    signs = np.array([1.0, 1.0, np.linalg.det(u @ vt)])
    rotation = (u * signs) @ vt
    scale = (values @ signs) / np.sum(a * a)
    translation = target.mean(0) - scale * rotation @ source.mean(0)
    return scale, rotation, translation


def read_model(model):
    subprocess.run(
        [
            "colmap",
            "model_converter",
            "--input_path",
            str(model),
            "--output_path",
            str(model),
            "--output_type",
            "TXT",
        ],
        check=True,
    )
    records = (model / "images.txt").read_text().splitlines()
    poses, observations = {}, {}
    for idx, row in enumerate(records):
        if not row.endswith(".jpg"):
            continue
        fields = row.split()
        qw, qx, qy, qz, *translation = map(float, fields[1:8])
        vector = np.array([qx, qy, qz])
        angle = 2 * np.arctan2(np.linalg.norm(vector), qw)
        rotation = cv2.Rodrigues(vector * angle / max(np.linalg.norm(vector), 1e-12))[0]
        frame = int(Path(fields[-1]).stem)
        poses[frame] = (rotation, np.array(translation))
        features = np.fromstring(records[idx + 1], sep=" ").reshape(-1, 3)
        observations[int(fields[0])] = features[:, 2].astype(int)
    points = {}
    for row in (model / "points3D.txt").read_text().splitlines():
        if not row.startswith("#"):
            fields = row.split()
            points[int(fields[0])] = np.array(fields[1:4], float)
    fields = (model / "cameras.txt").read_text().splitlines()[-1].split()
    if fields[1:4] != ["SIMPLE_RADIAL", "720", "1280"]:
        raise ValueError(f"Unsupported camera: {fields}")
    f, cx, cy, k = map(float, fields[-4:])
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    return poses, observations, points, K, np.array([k, 0.0, 0.0, 0.0])


def triangulate(observations, poses, K, distortion):
    rows = []
    for frame, pixel in observations:
        rotation, t = poses[frame]
        projection = np.column_stack((rotation, t))
        u, v = cv2.undistortPoints(
            np.float64(pixel).reshape(1, 1, 2), K, distortion
        ).ravel()
        rows.extend(
            [u * projection[2] - projection[0], v * projection[2] - projection[1]]
        )
    point = np.linalg.svd(rows)[2][-1]
    return point[:3] / point[3]


def table_transform(station, poses, K, distortion):
    observations = {}
    for view in ANNOTATIONS[station]:
        if view["frame"] in poses:
            world, pixels = anchors(default_station().layout, view["anchors"])
            for point, uv in zip(world, pixels):
                observations.setdefault(tuple(point), []).append((view["frame"], uv))
    shared = [point for point, rays in observations.items() if len(rays) >= 2]
    if len(shared) < 3:
        raise ValueError("Insufficient repeated tape landmarks")
    source = np.stack(
        [triangulate(observations[p], poses, K, distortion) for p in shared]
    )
    return fit_similarity(source, np.array(shared))


def load_features(database, query):
    with sqlite3.connect(database) as connection:
        return connection.execute(query).fetchall()


def localize(directory, frame, excluded, model, matcher, ids):
    _, _, points, K, dist = model
    db = directory / "held-out.db"
    if not db.exists():
        subprocess.run(
            [
                "colmap",
                "feature_extractor",
                "--database_path",
                str(db),
                "--image_path",
                str(directory / "held_out"),
                "--ImageReader.single_camera",
                "1",
                "--FeatureExtraction.use_gpu",
                "0",
                "--FeatureExtraction.num_threads",
                "4",
                "--SiftExtraction.max_num_features",
                "4096",
            ],
            check=True,
        )
    rows = load_features(
        db,
        f"""SELECT k.cols,k.data,d.cols,d.data FROM images i
        JOIN keypoints k USING(image_id) JOIN descriptors d USING(image_id) WHERE i.name='{frame:05d}.jpg'""",
    )
    cols, k, dim, d = rows[0]
    uv = np.frombuffer(k, "float32").reshape(-1, cols)[:, :2]
    descriptors = np.frombuffer(d, "uint8").reshape(-1, dim).astype("float32")
    allowed = np.linalg.norm(uv[:, None] - excluded[None], axis=2).min(1) > 65
    matched = {}
    for candidates in matcher.knnMatch(descriptors[allowed], k=8):
        a = candidates[0]
        b = next(
            (other for other in candidates if ids[a.trainIdx] != ids[other.trainIdx]),
            None,
        )
        if b is not None and a.distance < 0.78 * b.distance:
            point_id = ids[a.trainIdx]
            if point_id not in matched or a.distance < matched[point_id][0]:
                matched[point_id] = (a.distance, a.queryIdx)
    xyz = np.stack([points[i] for i in matched])
    image_points = uv[allowed][[q for _, q in matched.values()]]
    ok, r, t, inliers = cv2.solvePnPRansac(
        xyz, image_points, K, dist, iterationsCount=2000, reprojectionError=4.0
    )
    if not ok or len(inliers) < 15:
        raise ValueError(f"Insufficient pose inliers for excluded view {frame}")
    r, t = cv2.solvePnPRefineLM(
        xyz[inliers[:, 0]], image_points[inliers[:, 0]], K, dist, r, t
    )
    return r, t, len(inliers)


def validate(station, directory):
    model = read_model(directory / "global/0")
    poses, observations, points, K, dist = model
    scale, rotation, t = table_transform(station, poses, K, dist)
    ref = json.loads(
        (ROOT / "configs/reconstruction/held_out_landmarks.json").read_text()
    )[station]
    board = np.array(
        [
            triangulate(
                [(int(f), 2 * np.array(p[i])) for f, p in ref["board_fit"].items()],
                poses,
                K,
                dist,
            )
            for i in range(4)
        ]
    )
    descriptors, ids = [], []
    for image_id, cols, blob in load_features(
        directory / "features.db", "SELECT image_id,cols,data FROM descriptors"
    ):
        if image_id in observations:
            labels = observations[image_id]
            valid = labels != -1
            descriptors.append(np.frombuffer(blob, "uint8").reshape(-1, cols)[valid])
            ids.extend(labels[valid])
    matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 64})
    matcher.add([np.concatenate(descriptors).astype("float32")])
    matcher.train()
    errors = {"table": [], "board": []}
    report = {
        "registered_fit_views": len(poses),
        "sparse_points": len(points),
        "metres_per_unit": scale,
        "rotation": rotation.tolist(),
        "translation": t.tolist(),
        "views": {},
    }
    report["right_board_corners_world_m"] = (scale * board @ rotation.T + t).tolist()
    board_edges = scale * np.linalg.norm(board - np.roll(board, 1, axis=0), axis=1)
    report["board_edge_check_mm"] = (1000 * board_edges).tolist()
    report["scale_check_nominal_mm"] = 32
    report["intrinsic"] = K.tolist()
    report["distortion"] = dist.tolist()
    for key, labels in ref["views"].items():
        frame = int(key)
        table, table_uv = anchors(default_station().layout, labels["table"])
        board_uv = 2 * np.array(labels["board"]).reshape(-1, 2)
        try:
            r, tr, n = localize(
                directory, frame, np.vstack((table_uv, board_uv)), model, matcher, ids
            )
        except ValueError as error:
            report["views"][key] = {"unresolved": str(error)}
            continue
        im = cv2.imread(str(directory / "held_out" / f"{frame:05d}.jpg"))
        world_to_camera = cv2.Rodrigues(r)[0] @ rotation.T
        camera_center = scale * rotation @ (-cv2.Rodrigues(r)[0].T @ tr.ravel()) + t
        stats = {
            "registration_inliers": n,
            "camera_center_m": camera_center.tolist(),
            "world_to_opencv_rotation": world_to_camera.tolist(),
        }
        for group, xyz, pixels in [
            ("table", (table - t) @ rotation / scale, table_uv),
            ("board", board, board_uv),
        ]:
            if not len(pixels):
                continue
            predicted = cv2.projectPoints(xyz, r, tr, K, dist)[0].reshape(-1, 2)
            err = np.linalg.norm(predicted - pixels, axis=1)
            errors[group].extend(err)
            stats[group + "_errors_px"] = err.tolist()
            for a, b in zip(pixels.astype(int), predicted.astype(int)):
                cv2.drawMarker(im, a, (0, 255, 0), cv2.MARKER_CROSS, 16, 2)
                cv2.circle(im, b, 7, (0, 0, 255), 2)
                cv2.line(im, a, b, (0, 200, 255), 1)
        cv2.imwrite(str(directory / f"held-out-{frame}.jpg"), im)
        report["views"][key] = stats
    report["landmarks"] = {
        g: {
            "count": len(v),
            "median_px": float(np.median(v)),
            "p90_px": float(np.percentile(v, 90)),
        }
        for g, v in errors.items()
    }
    (directory / "registration.json").write_text(json.dumps(report, indent=2))
    print(report["landmarks"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station", choices=STATIONS)
    args = parser.parse_args()
    validate(args.station, ROOT / "runs/walkthroughs" / args.station)
