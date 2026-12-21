"""Compare synchronized TA recordings with a complete simulated action replay.

Uses the local LeRobot v3 archive. No policy inference, robot or physical camera.
Run with uv run --locked --extra lerobot-data python -m scripts.verify_ta_cameras.
"""

import argparse
import csv
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from scripts import replay_ta_fixed as replay
from scripts.ta_wrist_audit import apply_left_fit, finger_edge


def jaw_intervals(state, *, require_closing=False):
    """Longest near-closed interval for red/right and optionally green/left."""
    for jaw, center in zip(state[:, 5::6].T[::-1], (31.0, 27.8)):
        inside = np.abs(jaw - center) < 1.05
        edges = np.flatnonzero(np.diff(np.r_[False, inside, False]))
        spans = edges.reshape(-1, 2)
        if require_closing:
            # Opening to an intermediate aperture can give a longer plateau
            # than a later grasp. Inspect only the recorded pre-contact motion.
            spans = [(a, b) for a, b in spans if a and
                     np.any(jaw[max(0, a - 10):a] >= center + 1.05)]
        if not len(spans):
            yield None
            continue
        start, stop = max(spans, key=lambda span: span[1] - span[0])
        if stop - start < 10:
            yield None
            continue
        end = stop - 1
        yield int(start), int(end)


def sample_times(state):
    """Keep the original image benchmark fixed, independent of timing revisions."""
    times = {0, len(state) - 1}
    for interval in jaw_intervals(state):
        if interval is None:
            continue
        start, end = interval
        times.update((start - 18, start + 2, (start + end) // 2, end - 6, end + 8))
    return sorted(int(t) for t in times if 0 <= t < len(state))


@lru_cache(maxsize=3)
def episodes(task):
    import duckdb

    directory = replay.ROOT / "dataset/lerobot-v3/real" / task / "meta/episodes"
    return duckdb.read_parquet(str(directory / "*/*.parquet")).order("episode_index").fetchnumpy()


def recording(task, episode, view, times, length):
    meta = episodes(task)
    stream = f"observation.images.{view}"
    fields = f"videos/{stream}/"
    path = (replay.ROOT / "dataset/lerobot-v3/real" / task / "videos" / stream
            / f"chunk-{meta[fields + 'chunk_index'][episode]:03d}"
            / f"file-{meta[fields + 'file_index'][episode]:03d}.mp4")
    start = round(30 * meta[fields + "from_timestamp"][episode])
    end = round(30 * meta[fields + "to_timestamp"][episode])
    if end - start != length or meta["episode_index"][episode] != episode:
        raise ValueError(f"Unaligned video metadata for {task} {episode} {view}")
    cap = cv2.VideoCapture(str(path))
    try:
        if cap.get(cv2.CAP_PROP_FPS) != 30 or not cap.set(cv2.CAP_PROP_POS_FRAMES, start):
            raise OSError(f"Cannot open 30 Hz recording {path}")
        frames = {}
        for t in range(length):
            if not cap.grab():
                raise OSError(f"Missing frame {start + t} in {path}")
            if t in times:
                ok, image = cap.retrieve()
                if not ok or image.shape != (480, 640, 3) or cap.get(cv2.CAP_PROP_POS_FRAMES) != start + t + 1:
                    raise OSError(f"Invalid frame {start + t} in {path}")
                frames[t] = image
        return frames
    finally:
        cap.release()


def target(image, green, front):
    b, g, r = cv2.split(image.astype(np.int16))
    if green:
        mask = (g > 55) & (g - np.maximum(r, b) > 24)
    else:
        mask = (r > 65) & (r - np.maximum(g, b) > 40)
    contours = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    if contours:
        m = cv2.moments(max(contours, key=cv2.contourArea))
        if m["m00"] >= (100 if front else 1200):
            return m["m10"] / m["m00"], m["m01"] / m["m00"], m["m00"]
    return np.nan, np.nan, np.nan


def sharpness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    grad = cv2.magnitude(dx, dy)
    return float(np.sum(grad**2) / max(np.sum(grad), 1))


def measurements(real, sim, view, task):
    small = [cv2.resize(im, (80, 60), interpolation=cv2.INTER_AREA) for im in (real, sim)]
    metrics = dict(
        mae_native=cv2.absdiff(real, sim).mean(),
        mae80=cv2.absdiff(*small).mean(),
        sharp_real=sharpness(real), sharp_sim=sharpness(sim),
    )
    for green in (False, True):
        color = "green" if green else "red"
        if view == "front":
            relevant = not green or task != "lift"
        else:
            relevant = (view == "left_wrist") == green
        for label, im in (("real", real), ("sim", sim)):
            if relevant:
                coords = target(im, green, view == "front")
            else:
                coords = (np.nan,) * 3
            for key, value in zip(("u", "v", "area"), coords):
                metrics[f"{color}_{label}_{key}"] = value
    for label, image in (("real", real), ("sim", sim)):
        edges = finger_edge(image) if view == "left_wrist" else (None,) * 4
        for y, x in zip((390, 410, 430, 450), edges, strict=True):
            metrics[f"{label}_edge{y}"] = x
    return metrics


def primary_hold(track):
    """Longest contiguous grip, bridging at most one missed 30 Hz sample."""
    mask = np.array(track, dtype=bool, copy=True)
    mask[1:-1] |= mask[:-2] & mask[2:]
    spans = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    if not len(spans):
        return None, None
    a, b = max(spans, key=lambda span: span[1] - span[0])
    return int(a), int(b - 1)


def contact_rows(task, episode, state, held):
    """Compare visible-rate simulated contact with a jaw proxy, including misses."""
    colors = ("red", "green") if task == "sort" else ("red",)
    intervals = jaw_intervals(state, require_closing=True)
    for color, interval, track in zip(colors, intervals, np.asarray(held).T, strict=True):
        hits = np.flatnonzero(track)
        start, end = interval or (None, None)
        grip_start, grip_end = primary_hold(track)
        yield dict(task=task, episode=episode, cube=color, jaw_start=start, jaw_end=end,
                   end_censored=int(end == len(state) - 1),
                   grip_start=grip_start, grip_end=grip_end,
                   first_held=int(hits[0]) if hits.size else None,
                   last_held=int(hits[-1]) if hits.size else None,
                   contact_spans=int(np.count_nonzero(np.diff(np.r_[0, track]) == 1)))


def compare(row, setup="ta_refined", contacts=None, *, left_fit=False, finger_model="baseline", outcomes=None, archive_top=False):
    task, episode = row["task"], int(row["episode"])
    data = replay.archive(task)
    state = np.stack(data["observation.state"][data["episode_index"] == episode])
    times = sample_times(state)
    views = ("front", "left_wrist", "right_wrist") if task == "sort" else ("front", "wrist")
    videos = {v: recording(task, episode, v, times, len(state)) for v in views}
    env = replay.replay_env(task, episode, setup, archive_top=archive_top)
    try:
        from so101.simulator import fingers
        fingers.configure(env, finger_model)
        if left_fit and task == "sort":
            apply_left_fit(env)
        path, requests = replay.initialize(env, row)
        steps = replay.replay_frames(env, path, requests, stop_at_terminal=False)
        slides = [(drive.arm, j) for drive in env.drives.values()
                  for j, joint in enumerate(drive.arm.get_active_joints())
                  if joint.name == fingers.FLEX_JOINT]
        travel = []
        held = []
        first_event = None
        for t in range(len(state)):
            if t:
                event = next(steps)
                first_event = first_event or event
            if slides:
                travel.append([arm.qpos[j] * 1000 for arm, j in slides])
            if contacts is not None:
                metrics, _ = env.measure()
                if task == "sort":
                    held.append([bool(metrics["objects"][color]["held_by"]) for color in ("red", "green")])
                else:
                    held.append([metrics["grasped"]])
            if t not in times:
                continue
            images = env.world.images(dual_arm=task == "sort")
            for v in views:
                yield dict(task=task, episode=episode, frame=t, camera=v,
                           split="reserved" if episode % 5 == 3 else "fit",
                           **measurements(videos[v][t], images[v][:, :, ::-1], v, task))
        if contacts is not None:
            contacts.extend(contact_rows(task, episode, state, held))
        if outcomes is not None:
            outcomes.append(dict(task=task, episode=episode, expected=int(row["expected_pass"]),
                                 passed=int(first_event == "success"),
                                 min_mm=float(np.min(travel)) if travel else None,
                                 max_mm=float(np.max(travel)) if travel else None,
                                 p99_mm=float(np.percentile(travel, 99)) if travel else None))
        if (outcomes is None or finger_model == "baseline") and (first_event == "success") != bool(int(row["expected_pass"])):
            raise ValueError(f"Outcome changed in {task} {episode}: {first_event}")
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", choices=["ta_refined", "ta_contact", *replay.WALKTHROUGHS], default="ta_refined")
    parser.add_argument("--output", type=Path, default=Path("runs/ta-camera-metrics.csv"))
    parser.add_argument("--contacts", type=Path, help="Optional 30 Hz jaw and contact interval CSV")
    parser.add_argument("--left-fit", action="store_true", help="Test experimental Sort wrist pose on ta_contact")
    parser.add_argument("--examples", action="store_true", help="Only Lift 0, Stack 13, Sort 43 and 68")
    parser.add_argument("--task", choices=replay.ENVS, help="Limit verification to one task")
    parser.add_argument("--refit-green", action="store_true", help="Experimental Sort replay placement")
    args = parser.parse_args()
    if args.refit_green and (args.setup not in ("ta_contact", *replay.WALKTHROUGHS) or args.task not in (None, "sort")):
        parser.error("--refit-green requires a contact-based profile and Sort recordings")
    if args.left_fit and args.setup != "ta_contact":
        parser.error("--left-fit requires --setup ta_contact")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    contacts = [] if args.contacts else None
    stats = defaultdict(list)
    writer = None
    with args.output.open("w", newline="") as stream:
        for key, case in replay.cases(args.setup, green_fit=args.refit_green).items():
            if args.task and key[0] != args.task:
                continue
            if args.examples and key not in replay.EXAMPLES:
                continue
            for row in compare(case, args.setup, contacts, left_fit=args.left_fit):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                stats[row["task"], row["camera"]].append(row["mae80"])
            print(*key, flush=True)
    for (task, camera), errors in stats.items():
        print(task, camera, len(errors), f"mean 80x60 absolute channel error {np.mean(errors):.3f}")
    if contacts:
        args.contacts.parent.mkdir(exist_ok=True, parents=True)
        with args.contacts.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=contacts[0].keys())
            writer.writeheader()
            writer.writerows(contacts)
    print("Saved", args.output)


if __name__ == "__main__":
    main()
