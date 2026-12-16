"""Measure simulated tipping and real vs simulated green outlines before closure."""

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.verify_ta_cameras import jaw_intervals, recording
from so101.simulator import fingers


def green_mask(bgr):
    """Same green threshold and minimum wrist contour area as verify_ta_cameras."""
    b, g, r = cv2.split(bgr.astype(np.int16))
    mask = ((g > 55) & (g - np.maximum(r, b) > 24)).astype(np.uint8)
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    result = np.zeros_like(mask)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) >= 1200:
            cv2.drawContours(result, [largest], -1, 1, -1)
    return result.astype(bool)


def overlap(a, b):
    """One missing mask scores zero. Two missing masks supply no evidence."""
    union = np.count_nonzero(a | b)
    return np.count_nonzero(a & b) / union if union else np.nan


def angle(cosine):
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def trace(row, model, end, samples, real):
    env = replay.replay_env("sort", int(row["episode"]), "ta_contact")
    try:
        fingers.configure(env, model)
        path, commands = replay.initialize(env, row)
        cube = env.cubes["green"]
        start = cube.pose.p.copy()
        rotation = cube.pose.to_transformation_matrix()[:3, :3]
        up = rotation[:, 2].copy()
        for t, _ in enumerate(replay.replay_frames(env, path, commands, stop_at_terminal=False), 1):
            previous, rotation = rotation, cube.pose.to_transformation_matrix()[:3, :3]
            if t < end - 60:
                continue
            names, grip = env.grasp(env.contacts(cube), "left")
            result = dict(episode=int(row["episode"]), model=model, frame=t, relative=t-end,
                          tilt_deg=angle(up @ rotation[:, 2]),
                          step_deg=angle((np.trace(previous.T @ rotation)-1)/2),
                          travel_mm=float(1000*np.linalg.norm(cube.pose.p[:2]-start[:2])),
                          fixed=int("gripper_link" in names),
                          moving=int("moving_jaw_so101_v1_link" in names), grip=int(grip),
                          real_pixels=None, sim_pixels=None, iou=None)
            if t in samples:
                sim = green_mask(env.world.images(dual_arm=True)["left_wrist"][:, :, ::-1])
                result.update(real_pixels=int(real[t].sum()), sim_pixels=int(sim.sum()),
                              iou=overlap(real[t], sim))
            yield result
            if t == end:
                break
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/ta-rotation"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.workers:
        parser.error("Choose a zero-based shard below --workers")
    args.out.mkdir(exist_ok=True, parents=True)
    cv2.setNumThreads(1)
    data = replay.archive("sort")
    records = replay.cases("ta_contact", green_fit=True)
    for i in range(args.shard, 100, args.workers):
        file = args.out / f"sort-{i:03}.csv"
        if file.exists():
            continue
        state = np.stack(data["observation.state"][data["episode_index"] == i])
        interval = list(jaw_intervals(state, require_closing=True))[-1]
        if interval is None:
            print("No recorded closing interval", i)
            continue
        end = interval[0]
        samples = set(range(max(1, end-60), end+1, 5))
        # Dense sampling in the final 0.5 s, including the tipping interval.
        samples.update(range(max(1, end-15), end+1))
        images = recording("sort", i, "left_wrist", samples, len(state))
        real = {t: green_mask(im) for t, im in images.items()}
        with file.with_suffix(".tmp").open("w", newline="") as stream:
            writer = None
            for model in ("baseline", "patch"):
                for r in trace(records["sort", i], model, end, samples, real):
                    if writer is None:
                        writer = csv.DictWriter(stream, fieldnames=r, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(r)
        file.with_suffix(".tmp").replace(file)
        print(i, flush=True)


if __name__ == "__main__":
    main()
