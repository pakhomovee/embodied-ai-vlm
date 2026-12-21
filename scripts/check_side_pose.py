"""Offline comparison of shoulder and elbow angles in a side photograph. No robot access."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

if __package__:
    from . import verify_follower_pose as geo
else:
    import verify_follower_pose as geo


def wrap(deg):
    return (np.asarray(deg) + 180) % 360 - 180


def directions(v):
    return np.degrees(np.arctan2(v[..., 1], v[..., 0]))


def hinge_points(shoulder, elbow):
    """Project URDF hinge axes onto the side plane, x forward and z up, in mm."""
    t = np.eye(4)
    points = []
    for (fixed, axis), angle in zip(geo.ARM[:4], [0, shoulder, elbow, 0], strict=True):
        t = t @ fixed
        points.append(t[[0, 2], 3])
        t[:3, :3] = t[:3, :3] @ geo.cv.Rodrigues(axis * np.radians(angle))[0]
    return np.array(points[1:])


LINKS = np.diff(hinge_points(0, 0), axis=0)
NEUTRAL = directions(LINKS)


def estimate(points, level):
    """Approximate side view. Direction of level is camera right along the horizontal."""
    points = np.asarray(points, float)
    level = np.asarray(level, float)
    if points.shape != (3, 2) or level.shape != (2, 2) or not np.isfinite(np.vstack([points, level])).all():
        raise ValueError("Provide three hinge centers and two reference points in pixels")
    vectors = np.diff(points, axis=0) * [1, -1]
    ref = (level[1] - level[0]) * [1, -1]
    if ref[0] <= 0 or np.min(np.linalg.norm(vectors, axis=1)) < 30:
        raise ValueError("Order horizontal endpoints left to right and check hinge centers")
    # Positive joint angles rotate the displacement vectors clockwise about +Y.
    tilt = directions(vectors) - directions(ref)
    q = wrap(np.diff(np.r_[0, NEUTRAL - tilt]))
    scale = np.linalg.norm(vectors, axis=1) / np.linalg.norm(LINKS, axis=1)
    return q, scale


def compare(observation, before, after, profile, fit):
    prior = before["registers"]
    end = after["registers"]
    for name in geo.JOINTS:
        for record in (prior[name], end[name]):
            if record["torque_enable"] or record["operating_mode"]:
                raise ValueError("Expected a relaxed position-mode snapshot")
        if any(end[name][k] != v for k, v in prior[name].items() if k != "position_ticks"):
            raise ValueError("Register settings changed between snapshots")
    a, b = [np.array([r[j]["position_ticks"] for j in geo.JOINTS]) for r in (prior, end)]
    if np.max(abs(a - b)) > 5:
        raise ValueError("Pose differed between snapshots. Use a matched photo and readings")
    ticks = (a + b) / 2
    return compare_angles(observation, ticks, profile, fit)


def match_photo(rows, timestamp, radius=0.65):
    """Require a stationary arm over the shutter interval on the two device clocks."""
    dt = datetime.fromisoformat(timestamp)
    if dt.tzinfo is None:
        raise ValueError("Missing UTC offset on photo time")
    t = rows[:, -1]
    if rows.shape[1] != 9 or not np.isfinite(rows).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Invalid sample shape, time or value")
    if np.ptp(t - rows[:, 0]) > 0.25:
        raise ValueError("Clock changed during capture")
    window = rows[np.abs(t - dt.timestamp()) <= radius]
    if len(window) < 8 or np.ptp(window[:, -1]) < radius * 2 - 0.2 or np.max(np.diff(window[:, -1])) > 0.2:
        raise ValueError("Missing readings near photo time")
    q = window[:, 2:8]
    if np.min(q) < 0 or np.max(q) > 4095 or np.max(np.ptp(q[:, :3], axis=0)) > 10:
        raise ValueError("Arm moved near the shutter time")
    return np.median(q, axis=0), {
        "photo_timestamp": timestamp,
        "samples": len(q),
        "window_s": float(np.ptp(window[:, -1])),
        "median_ticks": np.median(q, axis=0).tolist(),
        "spread_ticks": np.ptp(q, axis=0).tolist(),
    }


def compare_angles(observation, ticks, profile, fit):
    pts, level = observation["hinges_px"], observation["horizontal_px"]
    q, scale = estimate(pts, level)
    if scale.max() / scale.min() > 1.07:
        raise ValueError("Inconsistent scale, check the selected landmarks and perspective")
    hypotheses = {
        "range_midpoints": np.array(geo.normalized(profile, ticks)[1:3]),
        "grid_fit": (ticks[1:3] - 2047.5) * geo.SCALE + fit["joint_bias_from_2047_5_degrees"][1:3],
    }
    return {
        "status": "Approximate side view only. Perspective and landmark uncertainty remain. No hardware calibration.",
        "joint_order": ["shoulder_lift", "elbow_flex"],
        "encoder_ticks": ticks[1:3].tolist(),
        "side_degrees": q.tolist(),
        "elbow_above_shoulder_mm": float(np.diff(hinge_points(*q)[:, 1])[0]),
        "link_pixels_per_mm": scale.tolist(),
        "angle_neutral_links_degrees": NEUTRAL.tolist(),
        "comparisons": {
            name: {
                "angle_degrees": pred.tolist(),
                "side_minus_model_degrees": wrap(q - pred).tolist(),
                "elbow_above_shoulder_mm": float(np.diff(hinge_points(*pred)[:, 1])[0]),
            }
            for name, pred in hypotheses.items()
        },
    }


def compare_motion(reference, result):
    """Compare changes between two poses, cancelling any constant joint reference."""
    if not reference or any(r["joint_order"] != result["joint_order"] for r in reference):
        raise ValueError("Need matched shoulder and elbow records")
    ticks = np.array([r["encoder_ticks"] for r in reference])
    angles = np.array([r["side_degrees"] for r in reference])
    if np.max(np.ptp(ticks, axis=0)) > 5 or np.max(np.ptp(angles, axis=0)) > 3:
        raise ValueError("Reference views disagree or show different poses")
    expected = (np.array(result["encoder_ticks"]) - ticks.mean(0)) * geo.SCALE
    observed = wrap(np.array(result["side_degrees"]) - angles.mean(0))
    return {
        "photo_change_deg": observed.tolist(),
        "encoder_change_deg": expected.tolist(),
        "photo_minus_encoder_deg": wrap(observed - expected).tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ["landmarks", "out"]:
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--timed", type=Path, help="Use a timestamped read-only measurement log")
    parser.add_argument("--reference", type=Path, nargs="+", help="Side reports for a single earlier pose")
    parser.add_argument("--profile", type=Path, default=geo.OUT / "follower-candidate.json")
    parser.add_argument("--fit", type=Path, default=geo.OUT / "manual-check/offset-check.json")
    args = parser.parse_args()
    obs, profile, fit = (json.loads(p.read_text()) for p in (args.landmarks, args.profile, args.fit))
    if args.timed:
        if args.before or args.after:
            parser.error("Choose either a timed log or two stationary snapshots")
        with args.timed.open() as stream:
            reader = csv.reader(stream)
            if next(reader) != ["elapsed_s", "read_ms", *geo.JOINTS, "unix_s"]:
                raise ValueError("Unexpected measurement columns")
            ticks, summary = match_photo(np.asarray(list(reader), float), obs["timestamp"])
        result = compare_angles(obs, ticks, profile, fit)
        result["time_match"] = summary
    else:
        if not (args.before and args.after):
            parser.error("Provide --before and --after or --timed")
        result = compare(
            obs, json.loads(args.before.read_text()), json.loads(args.after.read_text()), profile, fit
        )
    if args.reference:
        result["motion"] = compare_motion([json.loads(r.read_text()) for r in args.reference], result)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
