"""Extract native sharp keyframes and solve a station independently with CPU COLMAP."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
STATIONS = json.loads((ROOT / "configs/reconstruction/walkthroughs.json").read_text())


def extract(source, directory, holdout):
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise OSError(source)
    fps = capture.get(cv2.CAP_PROP_FPS)
    for split in ("fit", "held_out"):
        (directory / split).mkdir(parents=True, exist_ok=True)
    if not 29.99 <= fps <= 30.01:
        raise ValueError(f"Annotations require the native 30 Hz timeline, got {fps}")
    records = []
    best = None
    index = 0

    def save(candidate):
        _, split, frame_id, score, frame = candidate
        name = f"{frame_id:05d}.jpg"
        if not cv2.imwrite(
            str(directory / split / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 96]
        ):
            raise OSError(name)
        records.append(
            {
                "name": name,
                "seconds": frame_id / fps,
                "split": split,
                "sharpness": score,
            }
        )

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        seconds = index / fps
        split = "held_out" if holdout[0] <= seconds < holdout[1] else "fit"
        bucket = int(seconds * 4)
        gray = cv2.cvtColor(cv2.resize(frame, None, fx=0.5, fy=0.5), cv2.COLOR_BGR2GRAY)
        score = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        if best and (bucket, split) != best[:2]:
            save(best)
            best = None
        if best is None or score > best[3]:
            best = (bucket, split, index, score, frame)
        index += 1
    if best:
        save(best)
    capture.release()
    if not records:
        raise ValueError(f"No decoded frames from {source}")
    expected = {(r["split"], r["name"]) for r in records}
    present = {
        (p.parent.name, p.name)
        for p in directory.glob("*/*.jpg")
        if p.parent.name in ("fit", "held_out")
    }
    if present != expected:
        raise ValueError(
            "Stale frames in output directory; use a fresh output directory"
        )
    (directory / "keyframes.json").write_text(json.dumps(records, indent=2))


def solve(directory):
    db = str(directory / "features.db")
    images = str(directory / "fit")
    sparse = directory / "global"
    sparse.mkdir(exist_ok=True)
    commands = [
        [
            "feature_extractor",
            "--database_path",
            db,
            "--image_path",
            images,
            "--ImageReader.single_camera",
            "1",
            "--FeatureExtraction.use_gpu",
            "0",
            "--FeatureExtraction.num_threads",
            "4",
            "--SiftExtraction.max_num_features",
            "4096",
        ],
        [
            "sequential_matcher",
            "--database_path",
            db,
            "--FeatureMatching.use_gpu",
            "0",
            "--FeatureMatching.num_threads",
            "4",
            "--SequentialMatching.overlap",
            "10",
        ],
        [
            "exhaustive_matcher",
            "--database_path",
            db,
            "--FeatureMatching.use_gpu",
            "0",
            "--FeatureMatching.num_threads",
            "4",
        ],
        [
            "mapper",
            "--database_path",
            db,
            "--image_path",
            images,
            "--output_path",
            str(sparse),
            "--Mapper.num_threads",
            "4",
        ],
    ]
    for command in commands:
        with (directory / f"{command[0]}.log").open("w") as log:
            subprocess.run(
                ["colmap", *command], stdout=log, stderr=subprocess.STDOUT, check=True
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("station", choices=STATIONS)
    parser.add_argument("--sources", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/walkthroughs")
    parser.add_argument("--extract-only", action="store_true")
    args = parser.parse_args()
    settings = STATIONS[args.station]
    directory = args.output / args.station
    source = args.sources / settings["file"]
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != settings["sha256"]:
        raise ValueError("Source differs from the movie used for the frozen landmarks")
    extract(source, directory, settings["holdout_seconds"])
    if not args.extract_only:
        solve(directory)
