"""Reproduce the TA fit and validation from saved files. No device I/O.

Run with python -m scripts.verify_ta_sim [--physics] [--policy].
See wiki/simulation/ta-calibration.md for the split and limitations.
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import cv2 as cv
import numpy as np

from scripts import audit_sim_vs_real as audit
from scripts.lift_reset_path import jaws
from scripts.mt06_wrist import training_view
from so101.actuator.ta import DEGREES_PER_TICK, demo_degrees, jaw_range
from so101.config import compose_run
from so101.data.supervision import wrist_chain
from so101.simulator.wrist import OPTICAL

RECORDS = audit.ROOT / "experiments/records"
OUT = audit.ROOT / "runs/console-v2/ta-twin"
TRAIN, K = training_view({"size": [640, 480]})


def optical(arm, side):
    p, r, _ = wrist_chain(arm, side=side)[-1]
    result = np.eye(4)
    result[:3] = np.c_[r @ OPTICAL, 1000 * p]
    return result


def corners(angle, camera, *, original=False):
    """Distal upper inner corners in pixels. All mesh coordinates here are mm."""
    fixed, moving, pivot, axis, _ = jaws()
    f = fixed[fixed[:, 2] < -94]
    m = moving[moving[:, 1] < -73]
    rotation = pivot[:3, :3] @ cv.Rodrigues(axis * angle)[0]
    m = np.einsum("ij,kj->ki", rotation, m) + pivot[:3, 3]
    if not original:
        f = f * [1, -1, 1]

    def tip(points, direction):
        loc = np.einsum("ij,jk->ik", points - camera[:3, 3], camera[:3, :3])
        assert loc[:, 2].min() > 0
        uv = loc[:, :2] * K[0, 0] / loc[:, 2:] + K[:2, 2]
        return uv[(direction * uv[:, 0] - uv[:, 1]).argmax()]

    sign = -1 if original else 1
    return np.array([tip(f, sign), tip(m, -sign)])


def fit(arm, old, side, q, truth, left_floor):
    """Least squares over camera aim plus the right jaw zero, with fixed spans."""
    base = np.diag([-1.0, -1.0, 1.0, 1.0]) @ optical(old, side)
    slope = arm.ta[side].span_ticks[-1] * DEGREES_PER_TICK / 100

    def residual(p):
        t = base.copy()
        t[:3, :3] = t[:3, :3] @ cv.Rodrigues(np.deg2rad(p[:3]))[0]
        floor = p[3] if side == "right" else left_floor
        angles = np.deg2rad((q - floor) * slope - 10)
        return (np.stack([corners(a, t) for a in angles]) - truth).ravel()

    p = np.array([0.0, 0.0, 0.0, 17.0] if side == "right" else [0.0, 0.0, 0.0])
    for _ in range(12):
        d = residual(p)
        jac = np.stack(
            [(residual(p + v) - d) / 0.001 for v in np.eye(len(p)) * 0.001], axis=1
        )
        p += np.linalg.lstsq(jac, -d, rcond=None)[0]
    return np.r_[p[:3], p[3] if side == "right" else left_floor]


def recorded_image(task, role, episodes, episode, frame):
    """Native wrist frame from its own video shard and timestamp."""
    base = episodes["dataset_from_index"][episode]
    path, offset = next(
        (path, k)
        for path, segments in audit.filenames("real", task, role, episodes).items()
        for k, _, b in segments
        if b == base
    )
    data = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-ss",
            str((offset + frame) / 30),
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    return np.frombuffer(data, np.uint8).reshape(480, 640, 3)


def edge_sigma(rgb, side):
    """Fit a softened step at the stationary finger. Reject low contrast or complex edges."""
    x, y = (213, 410) if side == "left" else (205, 445)
    a = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)[y : y + 20, x - 24 : x + 25].mean(0)
    contrast = a[-6:].mean() - a[:6].mean()
    if abs(contrast) < 38:
        return None
    v = (a - a[:6].mean()) / contrast
    # Logistic approximation to a Gaussian edge spread, allowing +/-6 px offset.
    sigma = np.arange(0.5, 12, 0.25)
    steps = np.arange(-24, 25)[None, None, :] - np.arange(-6, 7)[:, None, None]
    r = 1 / (1 + np.exp(-1.7 * steps / sigma[None, :, None]))
    err = np.mean((r - v) ** 2, axis=2)
    if np.min(err) > 0.025:
        return None
    return float(sigma[np.argmin(err) % len(sigma)])


def angle_at(arm, side, q):
    lo, hi, bounds = jaw_range(arm, side, *jaws()[-1])
    return lo + (hi - lo) * np.clip(q, *bounds) / 100


def landmark_metrics(arm, old, side, q, truth):
    angles = angle_at(arm, side, q)
    legacy = angle_at(old, side, q)
    updated = optical(arm, side)

    def score(angles, camera, original=False):
        points = np.stack([corners(a, camera, original=original) for a in angles])
        errors = np.linalg.norm(points - truth, axis=-1)
        return {
            "median_fixed_moving_px": audit.rounded(np.median(errors, axis=0)),
            "p90_fixed_moving_px": audit.rounded(np.percentile(errors, 90, axis=0)),
            "rms_px": round(float(np.mean(errors**2) ** 0.5), 3),
        }

    return {
        "n": len(q),
        "track1": score(legacy, optical(old, side), True),
        "mt06_nominal": score(legacy, TRAIN),
        "aim_only": score(legacy, updated),
        "calibrated": score(angles, updated),
    }


def validate(records, task, side, data, episodes, arm, old, images):
    role = side + "_wrist" if task == "sort" else "wrist"
    col = 5 if side == "left" else -1
    ids = episodes["episode_index"]
    held = (ids % 5 == 3) | (task == "stack")
    starts = episodes["dataset_from_index"]
    q = data["q"][:, :6] if side == "left" else data["q"][:, -6:]
    ticks = audit.infer_ticks(q, data["episode_index"] < len(ids) // 2)
    assert ticks == list(arm.ta[side].span_ticks)
    deg = demo_degrees(q, arm, side=side)
    target = np.array(arm[side + "_home_deg"])
    raw = np.array(old[side + "_home_deg"])
    np.testing.assert_allclose(
        demo_degrees(np.r_[raw, 0], arm, side=side)[:5], target, atol=1e-5
    )
    mean = deg[starts, :5].mean(axis=0)
    result = {
        "span_ticks": ticks,
        "episodes": len(ids),
        "rows": len(q),
        "held_episodes": int(held.sum()),
        "mean_deg": audit.rounded(mean),
        "target_deg": audit.rounded(target),
        "raw_target_mae_deg": round(float(abs(raw - mean).mean()), 5),
        "target_mae_deg": round(float(abs(target - mean).mean()), 5),
    }
    for split in ("fit", "test"):
        selected = [
            r
            for r in records
            if (r["task"], r["side"], r["split"]) == (task, side, split)
        ]
        if not selected:
            continue
        indices = np.array([(int(r["episode"]), int(r["frame"])) for r in selected])
        e, t = indices.T
        assert np.all(held[e] == (split == "test")) and np.all(
            t < episodes["length"][e]
        )
        sample = q[starts[e] + t, 5]
        truth = np.array(
            [
                [float(r[k]) for k in ("fixed_x", "fixed_y", "moving_x", "moving_y")]
                for r in selected
            ]
        ).reshape(-1, 2, 2)
        if split == "fit":
            floor = round(float(np.median(q[starts[~held], 5])), 2)
            refit = fit(arm, old, side, sample, truth, floor)
            np.testing.assert_allclose(
                refit,
                [*arm.ta[side].optical_rotvec_deg, arm.ta[side].lower_pct],
                atol=0.01,
            )
            result["refit_rotvec_deg_lower_pct"] = audit.rounded(refit)
        metrics = landmark_metrics(arm, old, side, sample, truth)
        if split == "test":
            assert metrics["calibrated"]["rms_px"] < min(
                metrics["aim_only"]["rms_px"], metrics["track1"]["rms_px"]
            )
        sigmas = []
        for episode, frame in indices:
            rgb = recorded_image(task, role, episodes, int(episode), int(frame))
            s = edge_sigma(rgb, side)
            if s is not None:
                sigmas.append(s)
            if split == "test":
                images[task, side, int(episode), int(frame)] = rgb
        metrics["edge_count"] = len(sigmas)
        metrics["edge_sigma_px"] = float(np.median(sigmas)) if sigmas else None
        result[split] = metrics
    sampled, colors = audit.scan("real", task, role, episodes)
    close = (
        np.convolve((data["a"][:, col] <= 21).astype(int), np.ones(6, int), "full")[
            : len(q)
        ]
        == 6
    )
    keep = held[data["episode_index"]] & close & (data["frame_index"] >= 5)
    idx = sampled[keep[sampled] & (colors[:, 6 if side == "left" else 5] > 5)]
    result["closure_proxy"] = {
        "frames": len(idx),
        "episodes": len(np.unique(data["episode_index"][idx])),
        "jaw_p05_p50_p95": audit.quantile(q[idx, 5]),
    }
    if task == "lift":
        result["final_jaw_p05_p50_p95"] = audit.quantile(
            q[episodes["dataset_to_index"][held] - 1, 5]
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--physics",
        action="store_true",
        help="also run SAPIEN and render paired samples",
    )
    parser.add_argument(
        "--policy", action="store_true", help="also run the frozen MT-06 release"
    )
    parser.add_argument("--output", type=Path, default=OUT / "results.json")
    args = parser.parse_args()
    output = args.output.resolve()
    OUT.mkdir(exist_ok=True, parents=True)
    audit.OUT.mkdir(exist_ok=True, parents=True)
    with (RECORDS / "ta-wrist-landmarks.csv").open() as f:
        records = list(csv.DictReader(f))
    results = {}
    images = {}
    archive = {}
    for task in audit.TASKS:
        archive[task] = data, eps = audit.rows("real", task)
        arm = compose_run(task + "_env", ["setup=ta"]).setup.arm
        old = compose_run(task + "_env").setup.arm
        for side in ("left", "right") if task == "sort" else ("right",):
            result = validate(records, task, side, data, eps, arm, old, images)
            results[task + "_" + side] = result
            print(task, side, result["test"]["calibrated"], flush=True)
    if args.physics or args.policy:
        from scripts.ta_sim_physics import simulate

        results["simulation"] = simulate(archive, images, args.policy, OUT)
    output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()
