"""Offline MT-01 Stack camera check. Reads saved images and measured states only."""

import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import torch

# Reviewed files from StanleyYang/so101-multitask-dagger-mt01 at d7cf16a4e5343d387ce71b4ab9bde15eb00fc473.
FILES = {
    "modeling_so101.py": "4f8f098be3d0b48c9303a1d9fdd9f8faf24730a7c2e06434dcd772aae08a78ca",
    "config.json": "05da2b3156535377cf9e9a7900cb4dc8c2e63b26cb75ece83e93948451fecd10",
    "model.safetensors": "e237845b8459bd18a3e2bb8f76cc6b55ca86f9d3dd8b15ab16537c92e31cce6c",
}


def load_model(folder):
    for name, digest in FILES.items():
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected MT-01 file {name}")
    spec = importlib.util.spec_from_file_location("mt01", folder / "modeling_so101.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.load_policy(folder, device="cpu").eval()


def course_starts(root):
    import duckdb

    states = duckdb.read_parquet(str(root / "data/chunk-*/*.parquet"))
    first = dict(states.filter("frame_index=0").select('episode_index, "observation.state"').fetchall())
    episodes = duckdb.read_parquet(str(root / "meta/episodes/chunk-*/*.parquet"))
    columns = ["episode_index"] + [
        f'"videos/observation.images.{view}/{key}"'
        for view in ("front", "wrist") for key in ("chunk_index", "file_index", "from_timestamp")
    ]
    for ep, *meta in episodes.select(", ".join(columns)).order("episode_index").fetchall():
        images = []
        for view, (chunk, file, start) in zip(("front", "wrist"), (meta[:3], meta[3:]), strict=True):
            path = root / f"videos/observation.images.{view}/chunk-{chunk:03d}/file-{file:03d}.mp4"
            video = cv.VideoCapture(str(path))
            try:
                fps = video.get(cv.CAP_PROP_FPS)
                frame = round(start * fps)
                if abs(fps - 30) > 0.01 or not video.set(cv.CAP_PROP_POS_FRAMES, frame):
                    raise ValueError(f"Cannot seek {path} to starting frame of episode {ep}")
                ok, image = video.read()
                if not ok or abs(video.get(cv.CAP_PROP_POS_FRAMES) - frame - 1) > 0.1:
                    raise ValueError(f"Missing start of episode {ep} in {path}")
                images.append(image)
            finally:
                video.release()
        yield ep, images, first[ep]


def saved_pair(folder):
    images = [cv.imread(str(folder / name), cv.IMREAD_COLOR) for name in ("front.png", "wrist.png")]
    yield folder.name, images, json.loads((folder / "state.json").read_text())


def color_region(rgb, channel):
    """Crude external check for an unobstructed colored cube, never an input to the policy."""
    r, g, b = cv.split(rgb.astype(np.int16))
    mask = (r - np.maximum(g, b) > 35) if channel == "red" else (g - np.maximum(r, b) > 20)
    n, _, stats, centers = cv.connectedComponentsWithStats(mask.astype(np.uint8))
    if n < 2:
        return 0, None
    largest = 1 + np.argmax(stats[1:, cv.CC_STAT_AREA])
    area = int(stats[largest, cv.CC_STAT_AREA])
    return area, centers[largest] if area >= 150 else None


@torch.inference_mode()
def inspect_start(model, episode, images, state, *, task_id=1):
    if len(images) != 2 or any(im is None or im.shape != (480, 640, 3) or im.dtype != np.uint8
                               for im in images):
        raise ValueError(f"Expected front and wrist uint8 images at 640 × 480 for {episode}")
    measured = np.asarray(state, dtype=np.float32)
    if measured.shape != (6,) or not np.isfinite(measured).all():
        raise ValueError(f"Expected six finite measured values for {episode}")
    rgb = [cv.cvtColor(im, cv.COLOR_BGR2RGB) for im in images]
    resized = np.stack([cv.resize(im, (192, 144), interpolation=cv.INTER_AREA) for im in rgb])
    history = torch.from_numpy(resized)[None, None].repeat(1, 4, 1, 1, 1, 1)
    q = torch.tensor([*measured, 0.0], dtype=torch.float32).reshape(1, 1, 1, 7).repeat(1, 4, 1, 1)
    _, xy, _ = model(history, q, torch.tensor([task_id]))
    pixels = xy[0, 0].numpy() * [640, 480]
    if not np.isfinite(pixels).all():
        raise ValueError(f"Invalid coordinate prediction for {episode}")
    row = {"episode": episode}
    for color, prediction in zip(("red", "green"), pixels, strict=True):
        if task_id == 0 and color == "green":
            continue
        area, center = color_region(rgb[0], color)
        row[f"{color}_area_px"] = area
        for i, axis in enumerate("xy"):
            row[f"{color}_mask_{axis}"] = round(float(center[i]), 2) if center is not None else ""
            row[f"{color}_model_{axis}"] = round(float(prediction[i]), 2)
        error = np.linalg.norm(prediction - center) if center is not None else None
        row[f"{color}_distance_px"] = round(float(error), 2) if error is not None else ""
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-dir", type=Path, default=Path("runs/iphone-sample/calibrated/mt01"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path, help="Local LeRobot v3 course Stack directory")
    source.add_argument("--pair", type=Path, help="Directory with front.png, wrist.png and state.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    model = load_model(args.policy_dir)
    samples = saved_pair(args.pair) if args.pair else course_starts(args.dataset)
    rows = [inspect_start(model, *sample) for sample in samples]
    if not rows:
        raise ValueError("No starts found")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for color in ("red", "green"):
        distances = [v for r in rows if (v := r[f"{color}_distance_px"]) != ""]
        print(color, len(distances), "of", len(rows), "usable color regions",
              "median and p95 in pixels", np.percentile(distances, [50, 95]).round(2) if distances else "n/a")
        if len(distances) < len(rows):
            print(f"Warning — {color} region missing or too small. Check roles, colors and occlusion.")


if __name__ == "__main__":
    main()
