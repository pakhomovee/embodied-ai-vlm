"""Audit the wrist timestamp offset using video motion of stationary table features.

All tracks come from the real video. The simulation receives recorded commands
and the first joint reading, then predicts camera motion at candidate delays.
"""

import argparse
import json

import cv2 as cv
import numpy as np

from so101.simulator.home_copy import REFINED, HomeCopy

from .home_copy_replay import OUT, TAKES, read, replay

K = np.array(REFINED["wrist_K"])
D = np.array(REFINED["wrist_D"])


def corners(frame):
    # Prefer high-contrast achromatic tape edges away from the fingers.
    roi = frame[:293]
    gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
    kernel = np.ones((11, 11), np.uint8)
    mask = (
        (cv.erode(gray, kernel) < 70)
        & (cv.dilate(gray, kernel) > 125)
        & (cv.dilate(np.ptp(roi, axis=2), kernel) < 60)
    )
    mask[:11] = mask[-12:] = False
    mask[:, :12] = mask[:, -12:] = False
    points = cv.goodFeaturesToTrack(gray, 48, 0.025, 11, mask=mask.astype(np.uint8), blockSize=7)
    return gray, points


def flow(a, b, points):
    """Select mutually consistent real-video tracks before looking at simulation."""
    if points is None:
        return np.empty((0, 4))
    options = {"winSize": (19, 19), "maxLevel": 3}
    end, valid, cost = cv.calcOpticalFlowPyrLK(a, b, points, None, **options)
    back, ok, _ = cv.calcOpticalFlowPyrLK(b, a, end, None, **options)
    keep = (valid & ok).ravel().astype(bool) & (cost.ravel() < 14)
    keep &= np.linalg.norm(back[:, 0] - points[:, 0], axis=1) < 0.65
    keep &= np.all((end[:, 0] > 10) & (end[:, 0] < np.array(b.shape[::-1]) - 10), axis=1)
    return np.c_[points[keep, 0], end[keep, 0]]


def tracks(folder):
    frames = [
        r
        for r in map(json.loads, (folder / "frames.jsonl").read_text().splitlines())
        if r["camera"] == "wrist"
    ]
    times = np.array([r["t"] for r in frames])
    if any(r["frame"] != i for i, r in enumerate(frames)) or np.any(np.diff(times) <= 0):
        raise ValueError(f"Missing or reordered wrist frames in {folder}")
    cap = cv.VideoCapture(str(folder / "wrist.mp4"))
    out = []
    previous = old = None
    try:
        for i, t in enumerate(times):
            ret, image = cap.read()
            if not ret:
                raise ValueError(f"Missing wrist frame {i} in {folder}")
            gray, pts = corners(image)
            if previous is not None:
                obs = flow(previous, gray, old)
                if len(obs):
                    out.append(np.c_[np.tile([times[i - 1], t], (len(obs), 1)), obs])
            previous, old = gray, pts
    finally:
        cap.release()
    if not out:
        raise ValueError(f"No usable wrist features in {folder}")
    return np.vstack(out), times


def cameras(label):
    poses = []

    def collect(sim, t):
        holder = next(link for link in sim.arm.links if link.name == "gripper_link")
        m = holder.entity_pose.to_transformation_matrix().astype(float)
        m[:3, 3] *= 1000
        poses.append(m @ sim.wrist_mount)

    replay(label, REFINED, sample=collect, visuals=False)
    return np.array(poses)


def warp(first, second, points):
    """Project through z=0 on the table, given world-from-camera poses in mm."""
    xy = cv.undistortPoints(points.astype(float), K, D).reshape(-1, 2)
    ray = first[:, :3, 2] + np.einsum("nij,nj->ni", first[:, :3, :2], xy)
    depth = np.divide(
        -first[:, 2, 3], ray[:, 2], out=np.zeros(len(ray)), where=abs(ray[:, 2]) > 1e-9
    )
    world = first[:, :3, 3] + ray * depth[:, None]
    xyz = np.einsum("nji,nj->ni", second[:, :3, :3], world - second[:, :3, 3])
    uv = cv.projectPoints(xyz, np.zeros(3), np.zeros(3), K, D)[0].reshape(-1, 2)
    valid = (depth > 20) & (depth < 600) & (xyz[:, 2] > 20) & (xyz[:, 2] < 600)
    return uv, valid


def evaluate(obs, poses):
    """Score the same pairs at every delay from 0 to 100 ms (240 Hz)."""
    hz = HomeCopy.hz
    nominal = round(REFINED["wrist_lag_s"] * hz)
    delays = range(round(0.1 * hz) + 1)
    ticks = np.rint(obs[:, :2] * hz).astype(int)
    valid = (obs[:, 0] > 0.125) & (ticks[:, 1] < len(poses)) & (ticks[:, 0] >= max(delays))
    errors = []
    for lag in delays:
        k = (ticks - lag).clip(0, len(poses) - 1)
        uv, good = warp(poses[k[:, 0]], poses[k[:, 1]], obs[:, 2:4])
        errors.append(np.linalg.norm(uv - obs[:, 4:6], axis=1))
        valid &= good
    fast = np.linalg.norm(obs[:, 2:4] - obs[:, 4:6], axis=1) > 5.0
    result = {"lag_ticks": nominal, "hz": hz}
    for name, mask in [("all", valid), ("fast", valid & fast)]:
        if not mask.any():
            result[name] = None
            continue
        e = np.asarray(errors)[:, mask]
        # A clipped mean limits the effect of points that are off the table.
        score = np.minimum(e, 18.0).mean(axis=1)
        result[name] = {
            "points": int(mask.sum()),
            "pairs": len(np.unique(obs[mask, 0])),
            "current_px": float(np.median(e[0])),
            "delayed_px": float(np.median(e[nominal])),
            "best_ticks": int(score.argmin()),
            "clipped_mean_px": score.tolist(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("takes", nargs="*", default=list(TAKES))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    cv.setNumThreads(1)
    for label in args.takes:
        obs, times = tracks(read(label)[0])
        report = evaluate(obs, cameras(label))
        report.update(frames=len(times), fps=(len(times) - 1) / (times[-1] - times[0]))
        (OUT / f"timing-{label}.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            label,
            round(report["fps"], 2),
            {k: v for k, v in (report["fast"] or {}).items() if k != "clipped_mean_px"},
            flush=True,
        )


if __name__ == "__main__":
    main()
