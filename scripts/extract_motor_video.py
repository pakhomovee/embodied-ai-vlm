"""Measure visible motion from the archived overhead camera, independent of replay.

The output contains image measurements on the 15 mm reference plane. Depth,
orientation, force and occluded positions cannot be recovered from this check.
"""

import argparse
import json
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from scripts.report_motor_tracking import MANIFEST, TASKS


@lru_cache(maxsize=4)
def camera(task, early):
    """Use the same pose, distortion and effective viewpoint as station_8490."""
    import sapien

    from so101.config import compose_run
    from so101.simulator.wrist import OPTICAL

    overrides = ["setup=station_8490", f"+wrist_fit@setup={task}"]
    if early:
        overrides.append("setup.front_view=sort_A")
    setup = compose_run(f"{task}_env", overrides).setup
    c = setup.cameras
    origin = 1000 * np.array(
        [
            c.front_from_near_m,
            setup.layout.working_width_m - c.front_from_left_m,
            c.front_height_m,
        ]
    )
    axes = (
        sapien.Pose(q=c.front_orientation_wxyz).to_transformation_matrix()[:3, :3]
        @ OPTICAL
    )
    intrinsic = np.array([[c.fx_px, 0, c.cx_px], [0, c.fy_px, c.cy_px], [0, 0, 1.0]])
    eye = origin + 1000 * np.array(c.front_viewpoint_delta_m)
    return origin, axes, intrinsic, np.array(c.distortion), c.front_edge_radius_px, eye


def hulls(bgr, count):
    """Find the red and green outlines. Skip contours clipped by the frame."""
    b, g, r = cv2.split(bgr)
    for i, (channel, second, margin, floor) in enumerate(
        [(r, g, 40, 65), (g, r, 24, 55)][:count]
    ):
        mask = cv2.compare(
            cv2.subtract(channel, cv2.max(b, second)), margin, cv2.CMP_GT
        )
        mask &= cv2.compare(channel, floor, cv2.CMP_GT)
        regions, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not regions:
            continue
        shape = max(regions, key=cv2.contourArea)
        if cv2.contourArea(shape) < 100:
            continue
        points = cv2.convexHull(shape)[:, 0]
        if (points.min(0) >= [2, 2]).all() and (points.max(0) <= [637, 477]).all():
            yield i, points


def features(task, episode, frames, length):
    from so101.simulator.front import source_pixels

    p, rotation, intrinsic, dist, radius, eye = camera(
        task, task == "sort" and episode < 49
    )
    count = 1 if task == "lift" else 2
    detections = {}
    index = -1
    for index, frame in enumerate(frames):
        if frame.shape != (480, 640, 3):
            raise ValueError(f"Expected native 640 by 480 BGR in {task} {episode}")
        for color, poly in hulls(frame, count):
            detections[index, color] = poly
    if index + 1 != length:
        raise ValueError("Incomplete recording")
    obs = np.full((length, count, 6), np.nan)
    if detections:
        xy = np.vstack(list(detections.values())).astype(float)
        rays = source_pixels(xy, intrinsic, dist, radius)
        direction = np.column_stack([rays, np.ones(len(rays))]) @ rotation.T
        points = p[:2] + direction[:, :2] * ((15.0 - p[2]) / direction[:, 2:])
        start = 0
        for key, region in detections.items():
            cloud = points[start : start + len(region)]
            start += len(region)
            center = (cloud.min(0) + cloud.max(0)) / 2
            poly = cloud.astype(np.float32)
            area = cv2.contourArea(poly)
            _, (w, h), _ = cv2.minAreaRect(poly)
            obs[key] = (*center, area, min(w, h), max(w, h), area / max(1.0, w * h))
    return obs, eye


def decode(task, episodes, directory):
    from scripts.demo_frame_reuse import jobs

    remaining = set(episodes)
    for _, view, video, segments in jobs(task):
        if view != "front" or not any(k in remaining for k, _, _ in segments):
            continue
        cap = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
        try:
            if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS) != 30:
                raise OSError(video)
            for episode, lo, hi in segments:
                if cap.get(cv2.CAP_PROP_POS_FRAMES) != lo:
                    raise ValueError("Unexpected frame index")
                if episode in remaining:
                    obs, eye = features(task, episode, frames(cap, lo, hi), hi - lo)
                    with (directory / f"{task}-{episode}.npz").open("xb") as stream:
                        np.savez_compressed(stream, obs=obs, eye=eye)
                    remaining.remove(episode)
                else:
                    for _ in range(lo, hi):
                        if not cap.grab():
                            raise OSError(video)
                if not remaining:
                    return
        finally:
            cap.release()
    if remaining:
        raise OSError(f"Missing {task} episodes {sorted(remaining)}")


def frames(cap, lo, hi):
    for k in range(lo, hi):
        ok, bgr = cap.read()
        if not ok:
            raise OSError(f"Missing video frame {k}")
        yield bgr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--split", choices=("train", "val", "test", "both"), required=True
    )
    parser.add_argument("--task", choices=TASKS)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    splits = json.loads(MANIFEST.read_text())
    for task in [args.task] if args.task else TASKS:
        parts = ("val", "test") if args.split == "both" else [args.split]
        episodes = [k for part in parts for k in splits[task][part]]
        decode(task, episodes, args.directory)
        print(f"Measured {len(episodes)} {task} recordings", flush=True)


if __name__ == "__main__":
    main()
