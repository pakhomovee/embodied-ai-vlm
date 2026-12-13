"""Publish the original recorder datasets as a local LeRobotDataset v3 release."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile

import duckdb
import numpy as np


TASKS = ("lift", "stack", "sort")
ROW_TYPES = {
    "action": "FLOAT[]", "observation.state": "FLOAT[]", "timestamp": "FLOAT",
    "frame_index": "BIGINT", "episode_index": "BIGINT", "index": "BIGINT", "task_index": "BIGINT",
}
PERCENTILES = (1, 10, 50, 90, 99)
STAT_TAGS = ("min", "max", "mean", "std", "count", "q01", "q10", "q50", "q90", "q99")
VIDEO_PATH = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
DATA_PATH = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"


@dataclass
class Episode:
    directory: Path
    metadata: dict
    steps: list
    digest: str


def json_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sql_string(text):
    return "'" + str(text).replace("'", "''") + "'"


def write_parquet(connection, path, rows, columns, metadata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    types = "{" + ", ".join(f"{sql_string(key)}: {sql_string(value)}" for key, value in columns.items()) + "}"
    options = "FORMAT PARQUET, COMPRESSION ZSTD"
    if metadata:
        options += ", KV_METADATA {" + ", ".join(
            f'"{key}": {sql_string(value)}' for key, value in metadata.items()
        ) + "}"
    staged = path.with_suffix(".tmp.parquet")
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, suffix=".jsonl", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            connection.execute(
                f"COPY (SELECT * FROM read_json({sql_string(stream.name)}, format='newline_delimited', "
                f"columns={types})) TO {sql_string(staged)} ({options})"
            )
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def load_episodes(root, task, names, cameras, fps):
    episodes = []
    skipped = 0
    for path in sorted(root.glob(f"{task}-*/episode.json")):
        directory = path.parent
        if directory.name.endswith(".partial"):
            continue
        meta_bytes = path.read_bytes()
        metadata = json.loads(meta_bytes)
        row_bytes = (directory / "steps.jsonl").read_bytes()
        steps = [json.loads(line) for line in row_bytes.splitlines()]
        expected_names = [name.replace(".", "_", 1) if name.startswith(("left.", "right.")) else name
                          for name in metadata["joint_order"]]
        if [name + ".pos" for name in expected_names] != names:
            raise ValueError(f"{directory}: joint order differs from the course schema")
        n = len(steps)
        if metadata["task"] != task or metadata["config"]["control_hz"] != fps:
            raise ValueError(f"{directory}: incompatible task or rate")
        if metadata["steps"] != n or metadata["frames"] != n + 1 or any(
                step.get("frame") != i for i, step in enumerate(steps)):
            raise ValueError(f"{directory}: action and frame counts disagree")
        expected = {f"{frame:06}.png" for frame in range(n + 1)}
        for camera in cameras:
            if {p.name for p in (directory / camera.rsplit(".", 1)[-1]).glob("*.png")} != expected:
                raise ValueError(f"{directory}: incomplete frames for {camera}")
        if not n:
            if metadata["outcome"] != "aborted":
                raise ValueError(f"{directory}: empty episode")
            skipped += 1
            continue
        digest = hashlib.sha256(meta_bytes + row_bytes).hexdigest()
        episodes.append(Episode(directory, metadata, steps, digest))
    if skipped:
        print(f"Sim {task}: skipped {skipped} zero-step aborted trials", flush=True)
    if not episodes:
        raise ValueError(f"No complete {task} episodes in {root}")
    return episodes


def measure(data, image=False):
    if image:
        # Downsampled RGB samples in [0, 1], kept in LeRobot's C×1×1 shape.
        n = len(data)
        data = np.moveaxis(data, -1, 0).reshape(3, -1).T
    else:
        n = len(data)
    percentiles = np.percentile(data, PERCENTILES, axis=0)
    values = (data.min(0), data.max(0), data.mean(0), data.std(0), np.array([n]), *percentiles)
    return {key: (value.reshape(3, 1, 1) if image and key != "count" else value).tolist()
            for key, value in zip(STAT_TAGS, values, strict=True)}


def merge_camera_stats(items):
    weight = np.asarray([item["count"][0] for item in items], dtype=float)
    means = np.asarray([item["mean"] for item in items])
    mean = np.average(means, axis=0, weights=weight)
    variance = np.average(np.asarray([item["std"] for item in items]) ** 2 + (means - mean) ** 2,
                          axis=0, weights=weight)
    return {"min": np.min([item["min"] for item in items], axis=0).tolist(),
            "max": np.max([item["max"] for item in items], axis=0).tolist(),
            "mean": mean.tolist(), "std": np.sqrt(variance).tolist(), "count": [int(weight.sum())],
            **{f"q{p:02}": np.average([item[f"q{p:02}"] for item in items], axis=0, weights=weight).tolist()
               for p in PERCENTILES}}


def video_info(path):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
         "stream=codec_name,width,height,pix_fmt,nb_frames,avg_frame_rate", "-of", "json", str(path)],
        check=True, capture_output=True, text=True,
    )
    stream, = json.loads(probe.stdout)["streams"]
    return stream


def encode(root, cache, index, episode, camera, fps):
    relative = VIDEO_PATH.format(video_key=camera, chunk_index=0, file_index=index)
    path = root / relative
    folder = episode.directory / camera.rsplit(".", 1)[-1]
    n = len(episode.steps)
    stamp = hashlib.sha256()
    stamp.update(f"h264-v1:{episode.digest}:{fps}".encode())
    for frame in range(n):
        stat = (folder / f"{frame:06}.png").stat()
        stamp.update(f"{stat.st_size}:{stat.st_mtime_ns};".encode())
    key = stamp.hexdigest()
    record = cache / f"{index:06d}-{folder.name}.json"
    if path.is_file() and record.is_file():
        existing = json.loads(record.read_text())
        if existing["key"] == key and existing["sha256"] == file_sha256(path):
            return existing["stats"]

    path.parent.mkdir(parents=True, exist_ok=True)
    staged = path.with_suffix(".tmp.mp4")
    filter_graph = (f"[0:v]trim=end_frame={n},split=2[v][s];"
                    "[s]select=not(mod(n\\,8)),scale=48:36,format=rgb24[stats]")
    command = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-filter_complex_threads", "1",
               "-framerate", str(fps), "-threads", "2", "-i", str(folder / "%06d.png"),
               "-filter_complex", filter_graph,
               "-map", "[v]", "-c:v", "libx264", "-threads", "2", "-preset", "veryfast",
               "-crf", "18", "-pix_fmt", "yuv420p", "-g", str(fps), "-movflags", "+faststart", str(staged),
               "-map", "[stats]", "-c:v", "rawvideo", "-threads", "1", "-fps_mode", "passthrough",
               "-f", "rawvideo", "pipe:1"]
    try:
        result = subprocess.run(command, capture_output=True)
        if result.returncode:
            raise RuntimeError(f"Encoding {folder}: {result.stderr.decode(errors='replace')}")
        stream = video_info(staged)
        if (int(stream["nb_frames"]) != n or (stream["width"], stream["height"]) != (640, 480)
                or stream["avg_frame_rate"] != f"{fps}/1" or stream["codec_name"] != "h264"):
            raise ValueError(f"Unexpected video layout for {folder}: {stream}")
        rgb = np.frombuffer(result.stdout, dtype=np.uint8).reshape(-1, 36, 48, 3) / 255.0
        if len(rgb) != (n - 1) // 8 + 1:
            raise ValueError(f"Video sample count differs for {folder}")
        stats = measure(rgb, image=True)
        staged.replace(path)
        json_file(record, {"key": key, "sha256": file_sha256(path), "stats": stats})
        return stats
    finally:
        staged.unlink(missing_ok=True)


def export_sim(connection, source, reference, destination, cache, task, workers):
    info = deepcopy(json.loads((reference / "meta/info.json").read_text()))
    features = info["features"]
    fps = info["fps"]
    names = features["action"]["names"]
    cameras = [key for key, item in features.items() if item["dtype"] == "video"]
    episodes = load_episodes(source, task, names, cameras, fps)
    prompt = episodes[0].metadata["prompt"]
    if not prompt or any(ep.metadata["prompt"] != prompt for ep in episodes):
        raise ValueError(f"Inconsistent simulation prompts for {task}")
    print(f"Sim {task}: {len(episodes)} episodes, {len(cameras)} views", flush=True)

    jobs = [(index, episode, camera) for index, episode in enumerate(episodes) for camera in cameras]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = pool.map(lambda job: encode(destination, cache, *job, fps), jobs)
        camera_stats = {}
        for completed, (job, stats) in enumerate(zip(jobs, results, strict=True), 1):
            camera_stats[(job[0], job[2])] = stats
            if completed % 20 == 0 or completed == len(jobs):
                print(f"  {task}: {completed}/{len(jobs)} video shards verified", flush=True)

    return publish_episodes(connection, reference, destination, task, episodes, camera_stats)


def publish_episodes(connection, reference, destination, task, episodes, camera_stats, *, excluded=None):
    """Write v3 tables for synchronized episodes whose video shards are already encoded."""
    info = json.loads((reference / "meta/info.json").read_text())
    features, fps = info["features"], info["fps"]
    names = features["action"]["names"]
    cameras = [key for key, item in features.items() if item["dtype"] == "video"]
    prompt = episodes[0].metadata["prompt"]
    if not prompt or any(ep.metadata["prompt"] != prompt for ep in episodes):
        raise ValueError(f"Inconsistent simulation prompts for {task}")
    rows, episode_rows, provenance = [], [], []
    episode_types = {"episode_index": "BIGINT", "tasks": "VARCHAR[]", "length": "BIGINT",
                     "data/chunk_index": "BIGINT", "data/file_index": "BIGINT",
                     "dataset_from_index": "BIGINT", "dataset_to_index": "BIGINT",
                     "meta/episodes/chunk_index": "BIGINT", "meta/episodes/file_index": "BIGINT"}
    for index, episode in enumerate(episodes):
        begin = len(rows)
        arms = ("left_arm", "right_arm") if task == "sort" else ("right_arm",)
        for frame, step in enumerate(episode.steps):
            state = [v for arm in arms for v in step["state"][arm]]
            target = step["applied_action"]
            if len(state) != len(names) or len(target) != len(names) or not np.isfinite(state + target).all():
                raise ValueError(f"{episode.directory}: invalid state/command at frame {frame}")
            rows.append({"action": target, "observation.state": state, "timestamp": frame / fps,
                         "frame_index": frame, "episode_index": index, "index": len(rows), "task_index": 0})

        n = len(episode.steps)
        record = {"episode_index": index, "tasks": [prompt], "length": n,
                  "data/chunk_index": 0, "data/file_index": 0, "dataset_from_index": begin,
                  "dataset_to_index": len(rows), "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0}
        for camera in cameras:
            prefix = f"videos/{camera}"
            for suffix, value, kind in (("chunk_index", 0, "BIGINT"), ("file_index", index, "BIGINT"),
                                        ("from_timestamp", 0.0, "DOUBLE"), ("to_timestamp", n / fps, "DOUBLE")):
                key = f"{prefix}/{suffix}"
                record[key] = value
                episode_types[key] = kind
        stats = {key: measure(np.asarray([row[key] for row in rows[begin:]]).reshape(n, -1))
                 for key in ROW_TYPES}
        stats.update({camera: camera_stats[index, camera] for camera in cameras})
        for key, fields in stats.items():
            for field, value in fields.items():
                name = f"stats/{key}/{field}"
                record[name] = value
                episode_types[name] = ("BIGINT[]" if field == "count" else
                                       "DOUBLE[][][]" if key in cameras else "DOUBLE[]")
        episode_rows.append(record)

        diagnostics = f"diagnostics/episode-{index:06d}.jsonl.gz"
        diag_path = destination / diagnostics
        diag_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(diag_path, "wt", encoding="utf-8") as stream:
            for step in episode.steps:
                stream.write(json.dumps({key: value for key, value in step.items()
                                         if key not in {"state", "applied_action"}}, allow_nan=False) + "\n")
        provenance.append({"episode_index": index, "original_episode": episode.directory.name,
                           "metadata_and_rows_sha256": episode.digest, "diagnostics": diagnostics,
                           "recording": episode.metadata})

    sample_data = min((reference / "data").glob("*/*.parquet"))
    metadata = {k.decode(): v.decode() for k, v in connection.execute(
        "SELECT key, value FROM parquet_kv_metadata(?) WHERE key::VARCHAR = 'huggingface'", [str(sample_data)]
    ).fetchall()}
    write_parquet(connection, destination / DATA_PATH.format(chunk_index=0, file_index=0),
                  rows, ROW_TYPES, metadata)
    write_parquet(connection, destination / "meta/episodes/chunk-000/file-000.parquet",
                  episode_rows, episode_types)
    # Keep the reference pandas index schema, but use the actual console prompt.
    task_metadata = {k.decode(): v.decode() for k, v in connection.execute(
        "SELECT key, value FROM parquet_kv_metadata(?) WHERE key::VARCHAR = 'pandas'",
        [str(reference / "meta/tasks.parquet")]
    ).fetchall()}
    write_parquet(connection, destination / "meta/tasks.parquet",
                  [{"task_index": 0, "__index_level_0__": prompt}],
                  {"task_index": "BIGINT", "__index_level_0__": "VARCHAR"}, task_metadata)
    stats = {key: measure(np.asarray([row[key] for row in rows]).reshape(len(rows), -1)) for key in ROW_TYPES}
    for camera in cameras:
        stats[camera] = merge_camera_stats([camera_stats[index, camera] for index in range(len(episodes))])
        features[camera]["info"].update({"video.codec": "h264", "video.pix_fmt": "yuv420p"})
    info.update(total_episodes=len(episodes), total_frames=len(rows), splits={"train": f"0:{len(episodes)}"},
                video_path=VIDEO_PATH, data_path=DATA_PATH)
    json_file(destination / "meta/stats.json", stats)
    json_file(destination / "meta/info.json", info)
    json_file(destination / "provenance.json", {"domain": "sim", "task": task,
                                                "episodes": provenance, "excluded": excluded or []})
    return {"episodes": len(episodes), "frames": len(rows),
            "outcomes": {name: sum(ep.metadata["outcome"] == name for ep in episodes)
                         for name in sorted({ep.metadata["outcome"] for ep in episodes})}}


def build_release(source, reference, destination, workers):
    if destination.exists():
        raise FileExistsError(f"Release already exists: {destination}")
    stage = destination.with_name("." + destination.name + ".partial")
    cache = stage.with_name(stage.name + "-cache")
    stage.mkdir(parents=True, exist_ok=True)
    manifest = {"format": "LeRobotDataset v3.0", "version": 1, "datasets": []}
    with duckdb.connect() as connection:
        for task in TASKS:
            real = reference / task
            info = json.loads((real / "meta/info.json").read_text())
            if info["codebase_version"] != "v3.0":
                raise ValueError(f"{real} is not a LeRobot v3 collection")
            for path in sorted(real.rglob("*")):
                if path.is_file() and path.suffix in {".json", ".mp4", ".parquet"}:
                    copy = stage / "real" / task / path.relative_to(real)
                    copy.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, copy)
                    if file_sha256(path) != file_sha256(copy):
                        raise RuntimeError(f"Copy mismatch for {path}")
            manifest["datasets"].append({"domain": "real", "task": task, "path": f"real/{task}",
                                         "episodes": info["total_episodes"], "frames": info["total_frames"]})
            stats = export_sim(connection, source / task, real, stage / "sim" / task, cache / task, task, workers)
            manifest["datasets"].append({"domain": "sim", "task": task, "path": f"sim/{task}", **stats})
    json_file(stage / "manifest.json", manifest)
    paths = sorted(path for path in stage.rglob("*") if path.is_file() and path.name != "SHA256SUMS")
    (stage / "SHA256SUMS").write_text("".join(
        f"{file_sha256(path)}  {path.relative_to(stage).as_posix()}\n" for path in paths
    ))
    stage.rename(destination)
    shutil.rmtree(cache)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", type=Path, default=Path("dataset/sim"))
    parser.add_argument("--reference", type=Path, default=Path("dataset/reference"))
    parser.add_argument("--output", type=Path, default=Path("dataset/lerobot-v3"))
    parser.add_argument("--workers", type=int, default=4, help="Concurrent FFmpeg processes")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    source, reference, destination = (path.resolve() for path in (args.sim, args.reference, args.output))
    if any(path == destination or path in destination.parents or destination in path.parents
           for path in (source, reference)):
        parser.error("--output must be separate from the source trees")
    print(json.dumps(build_release(source, reference, destination, args.workers), indent=2))
