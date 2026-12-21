"""Measure decoded frame equality within LeRobot episodes and inferred TA reuse."""

import csv
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs/diagnostic/reuse"
DATA = ROOT / "dataset/lerobot-v3/real"


def jobs(task):
    base = DATA / task
    info = json.loads((base / "meta/info.json").read_text())
    episodes = duckdb.read_parquet(str(base / "meta/episodes/*/*.parquet")).order(
        "episode_index"
    )
    episodes = episodes.project(
        ",".join(
            '"' + k + '"'
            for k in episodes.columns
            if k.startswith("videos/") or k in ("length", "episode_index")
        )
    ).fetchnumpy()
    assert info["fps"] == 30 and sum(episodes["length"]) == info["total_frames"]
    assert np.array_equal(episodes["episode_index"], np.arange(info["total_episodes"]))
    for stream in info["features"]:
        if not stream.startswith("observation.images."):
            continue
        key = "videos/" + stream + "/"
        groups = defaultdict(list)
        for i, length in enumerate(episodes["length"]):
            lo, hi = [
                round(30 * episodes[key + k + "_timestamp"][i]) for k in ("from", "to")
            ]
            assert hi - lo == length
            path = (
                base
                / "videos"
                / stream
                / f"chunk-{episodes[key + 'chunk_index'][i]:03d}"
                / f"file-{episodes[key + 'file_index'][i]:03d}.mp4"
            )
            groups[path].append((i, lo, hi))
        for path, segments in groups.items():
            yield task, stream.split(".")[-1], path, segments


def decode(job):
    task, view, path, segments = job
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != 30:
        raise RuntimeError(str(path))
    pos = 0
    rows = []
    try:
        for i, lo, hi in segments:
            assert pos == lo
            prev = None
            for t in range(hi - lo):
                ok, bgr = cap.read()
                if not ok or bgr.shape != (480, 640, 3) or bgr.dtype != np.uint8:
                    raise RuntimeError((str(path), pos))
                if prev is not None:
                    diff = int(cv2.norm(prev, bgr, cv2.NORM_L1))
                    rows.append((task, view, i, t, diff))
                prev = bgr
                pos += 1
        assert not cap.grab() and pos == int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        cap.release()
    print(task, view, path.stem, pos, flush=True)
    return rows


def extract():
    OUT.mkdir(exist_ok=True, parents=True)
    todo = [j for task in ("lift", "stack", "sort") for j in jobs(task)]
    with ThreadPoolExecutor(3) as pool, (OUT / "pairs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "view", "episode", "second_frame", "sum_abs_rgb"])
        for rows in pool.map(decode, todo):
            writer.writerows(rows)


def compare():
    import hashlib
    from zipfile import ZipFile

    from scripts.ta_session_audit import DIGEST, timing

    archive = Path.home() / "Downloads/ta-session-20261217.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Expected the December 17 TA session")
    (OUT.parent / "session").mkdir(exist_ok=True, parents=True)
    with ZipFile(archive) as z:
        task_by_run = {
            r["run_id"]: r["task"]
            for r in csv.DictReader(z.read("runs.csv").decode().splitlines())
        }
        timing(z)
    arrivals = defaultdict(list)
    with (OUT.parent / "session/timing.csv").open() as f:
        for r in csv.DictReader(f):
            task = task_by_run[r["run"]]
            side = r["arm"].split("_")[0]
            if side == "right":
                arrivals[task, "front", r["run"]].append(float(r["front_arrival_s"]))
            view = side + "_wrist" if task == "sort" else "wrist"
            arrivals[task, view, r["run"]].append(float(r["wrist_arrival_s"]))
    ta = defaultdict(list)
    for (task, view, run), times in arrivals.items():
        ta[task, view].extend(abs(np.diff(times)) * 1000)
    pairs = defaultdict(list)
    with (OUT / "pairs.csv").open() as f:
        for r in csv.DictReader(f):
            pairs[r["task"], r["view"]].append(int(r["sum_abs_rgb"]))
    assert pairs.keys() == ta.keys()
    summary = []
    for (task, view), values in pairs.items():
        info = json.loads((DATA / task / "meta/info.json").read_text())
        assert len(values) == info["total_frames"] - info["total_episodes"]
        d = np.array(values) / (640 * 480 * 3)
        age = np.array(ta[task, view])
        summary.append(
            {
                "task": task,
                "camera": view,
                "demo_pairs": len(d),
                "exact_count": int(sum(d == 0)),
                "exact_pct": 100 * np.mean(d == 0),
                **{
                    f"mae_le_{t}_pct": 100 * np.mean(d <= t)
                    for t in (0.05, 0.1, 0.2, 0.5)
                },
                "ta_pairs": len(age),
                "ta_inferred_count": int(sum(age < 1)),
                **{f"ta_below_{t}ms_pct": 100 * np.mean(age < t) for t in (0.5, 1, 2)},
            }
        )
    with (ROOT / "experiments/records/camera-diagnostic/frame-reuse.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)


if __name__ == "__main__":
    import sys

    if "--cached" not in sys.argv:
        extract()
    compare()
