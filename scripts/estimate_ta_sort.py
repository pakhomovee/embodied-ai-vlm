"""Rebuild Sort starting poses from the TA front videos without loading actions or results."""

import argparse
import csv
import json
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import duckdb

from so101.config import compose_run
from so101.simulator.setup import station_from
from so101.simulator.ta_placement import sort_initial_poses

SORT = Path(__file__).resolve().parents[1] / "dataset/lerobot-v3/real/sort"
STREAM = "observation.images.front"
OPENING = (0, 2, 4, 6, 8)


@lru_cache(maxsize=1)
def clips(root):
    info = json.loads((root / "meta/info.json").read_text())
    prefix = f"videos/{STREAM}/"
    episodes = duckdb.read_parquet(str(root / "meta/episodes/*/*.parquet"))
    result = {}
    for i, n, chunk, file, start in episodes.select(
        'episode_index, length, "' + prefix + 'chunk_index", "'
        + prefix + 'file_index", "' + prefix + 'from_timestamp"'
    ).fetchall():
        path = info["video_path"].format(video_key=STREAM, chunk_index=chunk, file_index=file)
        result[i] = root / path, round(start * info["fps"]), n
    return result


@lru_cache(maxsize=2)
def station(view):
    config = compose_run("sort_env", ["setup=ta_refined", f"setup.front_view={view}"])
    return station_from(config.setup)


def estimate(episode, root=SORT):
    """Read five opening frames from this episode only, before pickup."""
    path, start, n = clips(root)[episode]
    if n <= OPENING[-1]:
        raise ValueError(f"Too few frames in Sort {episode}")
    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        for j in range(OPENING[-1] + 1):
            if not cap.grab() or cap.get(cv2.CAP_PROP_POS_FRAMES) != start + j + 1:
                raise OSError(f"Cannot read Sort {episode} frame {j} from {path}")
            if j in OPENING:
                ok, frame = cap.retrieve()
                if not ok:
                    raise OSError(f"Cannot decode {path} at {start + j}")
                frames.append(frame)
    finally:
        cap.release()
    view = "sort_A" if episode < 49 else "sort_B"
    row = {"episode": episode}
    for role, (center, yaw, rms) in sort_initial_poses(frames, station(view)).items():
        row[f"{role}_x_m"], row[f"{role}_y_m"] = center
        row[f"{role}_yaw_rad"] = yaw
        row[f"{role}_outline_rms_mm"] = rms * 1000
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=SORT)
    args = parser.parse_args()
    writer = None
    for i in sorted(clips(args.root)):
        row = estimate(i, args.root)
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
        writer.writerow(row)


if __name__ == "__main__":
    main()
