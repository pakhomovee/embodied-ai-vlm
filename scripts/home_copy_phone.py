"""Fit and audit overhead projection from the eight holes on the lower arm.

Run with --fit to estimate pinhole intrinsics and delivery lag on the free-motion
take only. Replays receive sent commands and the initial measured state.
"""

import argparse
import json

import cv2 as cv
import numpy as np

from so101.simulator.home_copy import PHOTOMETRIC, PILOT, phone_pose

from .home_copy_replay import OUT, TAKES, read, replay

# Centers of the rectangular cutouts in the lower_arm_link visual mesh, mm.
HOLES = np.array(
    [[x, 20.6, z] for x in (-109.7, -99.7) for z in (6.2, 14.4, 22.6, 30.8)]
)
K0 = np.array(PHOTOMETRIC["phone_K"], float)
HZ = 240


def trajectory(label, config=PHOTOMETRIC):
    poses = []

    def record(sim, time):
        if not poses:
            link = next(part for part in sim.arm.links if part.name == "lower_arm_link")
            record.link = link
            if sim.hz != HZ:
                raise ValueError("Unexpected simulation rate")
        poses.append(record.link.entity.pose.to_transformation_matrix())

    replay(label, config, record, visuals=False)
    p = np.stack(poses).astype(float)
    return HOLES @ p[:, :3, :3].transpose(0, 2, 1) + p[:, None, :3, 3] * 1000


def pixels(meta, k, xyz):
    cam = phone_pose(meta, k)
    rays = (xyz - cam[:3, 3]) @ cam[:3, :3] @ k.T
    return rays[..., :2] / rays[..., 2:]


def centroids(gray):
    """Subpixel centroids of small dark components on the white shell."""
    blurred = cv.GaussianBlur(gray, (5, 5), 0.74)
    dark = cv.morphologyEx(blurred, cv.MORPH_CLOSE, np.ones((10, 10), np.uint8))
    signal = dark.astype(float) - blurred
    peak = cv.dilate(signal, np.ones((9, 9), np.uint8))
    mask = cv.GaussianBlur(signal, (3, 3), 0.8) > np.maximum(17.0, 0.43 * peak)
    _, labels, stats, _ = cv.connectedComponentsWithStats(np.uint8(mask))
    detections = []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (7 <= area <= 155 and min(w, h) >= 3 and max(w, h) <= 18):
            continue
        if area < 0.38 * w * h:
            continue
        roi = np.s_[y : y + h, x : x + w]
        local = np.where(labels[roi] == i, signal[roi], 0)
        moments = cv.moments(local)
        if moments["m00"] > 0:
            detections.append(
                [
                    x + moments["m10"] / moments["m00"],
                    y + moments["m01"] / moments["m00"],
                    local.max(),
                ]
            )
    return np.asarray(detections, float).reshape(-1, 3)


def identify(nominal, candidates):
    """Match the whole two-by-four pattern, allowing a common translation.

    Only the old camera is used for detection. Never pick a different set
    of observations for a candidate calibration.
    """
    if len(candidates) < 8:
        return None
    offsets = candidates[None, :, :2] - nominal[:, None, :]
    init = offsets.reshape(-1, 2)
    init = init[np.linalg.norm(init, axis=1) < 65]
    if not len(init):
        return None
    for radius in (5.0, 3.3):
        d2 = np.sum((offsets[None] - init[:, None, None]) ** 2, -1)
        idx = d2.argmin(-1)
        weights = np.maximum(1 - d2.min(-1) / radius**2, 0) ** 0.6
        scores = weights.sum(1) - 0.001 * np.linalg.norm(init, axis=1)
        if scores.max() < 3.0:
            return None
        keep = np.argsort(-scores)[:5]
        w = weights[keep, :, None]
        delta = candidates[idx[keep], :2] - nominal
        init = (delta * w).sum(1) / np.maximum(0.1, w.sum(1))
    d2 = np.sum((offsets - init[0]) ** 2, -1)
    ids = d2.argmin(-1)
    if np.unique(ids).size < 8 or np.any(d2.min(-1) >= 7.5):
        return None
    matches = candidates[ids]
    if matches[:, 2].min() <= 23 or np.median(matches[:, 2]) < 39:
        return None
    return matches[:, :2]


def detect(folder, meta, xyz):
    frames = [
        r
        for r in map(json.loads, (folder / "frames.jsonl").read_text().splitlines())
        if r["camera"] == "phone"
    ]
    t = np.array([row["t"] for row in frames])
    if any(r["frame"] != i for i, r in enumerate(frames)) or np.any(np.diff(t) <= 0):
        raise ValueError(f"Missing or reordered phone frames in {folder}")
    # Wide search around the legacy prediction, using a fixed rough latency.
    ticks = np.rint((t - 0.077) * HZ).astype(int).clip(0, len(xyz) - 1)
    nominal = pixels(meta, K0, xyz[ticks])
    cap = cv.VideoCapture(str(folder / "phone.mp4"))
    ids, obs = [], []
    try:
        for i, shape in enumerate(nominal):
            ok, image = cap.read()
            if not ok:
                raise ValueError(f"Missing phone frame {i} in {folder}")
            u, v = shape.mean(0).round().astype(int)
            x, y = max(0, u - 99), max(0, v - 99)
            if u < 0 or v < 0 or x >= image.shape[1] or y >= image.shape[0]:
                continue
            gray = cv.cvtColor(image[y : v + 99, x : u + 99], cv.COLOR_BGR2GRAY)
            candidates = centroids(gray)
            candidates[:, :2] += [x, y]
            uv = identify(shape, candidates)
            if uv is not None:
                obs.append(uv)
                ids.append(i)
    finally:
        cap.release()
    if not ids:
        raise ValueError(f"No visible lower arm patterns in {folder}")
    return t[ids], np.stack(obs), len(t)


def intrinsics(focal, cx, cy):
    return np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]], float)


def fit(meta, xyz, t, obs):
    from scipy.optimize import least_squares

    valid = np.flatnonzero((t >= 0.18) & (t * HZ < len(xyz) - 1))
    if len(valid) < 32:
        raise ValueError("Insufficient visible arm motion")
    sel = valid[
        np.linspace(0, len(valid) - 1, min(len(valid), 256)).round().astype(int)
    ]
    start = np.array([0.077, K0[0, 0], K0[0, 2], K0[1, 2]])

    def residual(x):
        tick = (t[sel] - x[0]) * HZ
        lo = np.floor(tick).astype(int)
        interp = xyz[lo] + (xyz[lo + 1] - xyz[lo]) * (tick - lo)[:, None, None]
        err = pixels(meta, intrinsics(*x[1:]), interp) - obs[sel]
        mean = err.mean(1)
        prior = 1.5 * (x - start) / [0.035, 40.0, 20.0, 20.0]
        return np.r_[mean.ravel(), 1.4 * (err - mean[:, None]).ravel(), prior]

    params = start.copy()
    for width in (6.0, 2.0):
        params = least_squares(
            residual,
            params,
            x_scale="jac",
            loss="soft_l1",
            f_scale=width,
            ftol=2e-7,
            bounds=([0, 650, 575, 290], [0.18, 930, 705, 430]),
        ).x
    return {
        "phone_K": intrinsics(*params[1:]).round(5).tolist(),
        "phone_lag_s": round(float(params[0]), 7),
    }


def score(meta, xyz, t, obs, config):
    k = np.array(config["phone_K"], float)
    ticks = np.rint(t * HZ).astype(int)
    lag = round(config["phone_lag_s"] * HZ)
    keep = (ticks >= lag) & (ticks < len(xyz))
    if not keep.any():
        raise ValueError("No jointly observable frames")
    result = {"matched_frames": int(keep.sum()), "lag_ticks": lag}
    for name, camera, delay in [
        ("original", K0, 0),
        ("delay", K0, lag),
        ("projection", k, 0),
        ("both", k, lag),
    ]:
        uv = pixels(meta, camera, xyz[ticks[keep] - delay])
        error = uv - obs[keep]
        center = np.linalg.norm(error.mean(1), axis=-1)
        result[name] = {
            "median_px": float(np.median(center)),
            "p95_px": float(np.percentile(center, 95)),
            "per_hole_median_px": float(np.median(np.linalg.norm(error, axis=-1))),
        }
    return result


def audit(label, calibration=None):
    folder, meta, *_ = read(label)
    xyz = trajectory(label)
    t, obs, n = detect(folder, meta, xyz)
    if calibration is None:
        if label != "1":
            raise ValueError("Fit on the free-motion take only")
        calibration = fit(meta, xyz, t, obs)
        (OUT / "phone-fit.json").write_text(json.dumps(calibration, indent=2) + "\n")
    result = {
        "take": label,
        "frames": n,
        "detected": len(t),
        "calibration": calibration,
    }
    result.update(score(meta, xyz, t, obs, calibration))
    (OUT / f"phone-{label}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        label,
        result["matched_frames"],
        *(
            round(result[k]["median_px"], 3)
            for k in ("original", "delay", "projection", "both")
        ),
        flush=True,
    )
    return calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("takes", nargs="*", default=list(TAKES))
    parser.add_argument("--fit", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.fit:
        calibration = audit("1")
    else:
        calibration = {k: PILOT[k] for k in ("phone_K", "phone_lag_s")}
    for label in args.takes:
        if args.fit and label == "1":
            continue
        audit(label, calibration)


if __name__ == "__main__":
    main()
