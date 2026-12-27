"""Measure loaded jaw deflection independently of the cube tracker.

Run with `uv run --locked --with scipy python -m scripts.home_copy_jaw`.
The free-motion take supplies an unloaded reference. The video and encoder
readings are used only by the scorer, never by the simulated drive.
"""

import argparse
import json
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from so101.simulator.home_copy import PILOT

from .home_copy_replay import OUT, TAKES, read, replay
from .home_servo_audit import intervals

# Two faint marks on the body of the moving finger. Locations estimated from
# unloaded wrist images, in the moving jaw link's local coordinates (mm).
MARKS = np.array([[0.25, -50.58, 13.33], [1.63, -41.09, 13.02]])
JAW = "moving_jaw_so101_v1_link"
CARRIER = "moving_jaw_carrier"
PICKS = tuple(t for t in TAKES if t != "1")


@dataclass
class Sample:
    q: float
    loaded: bool
    t: np.ndarray
    uv: np.ndarray


def locate(image, seed):
    """Fit a dark elliptical spot and a local brightness plane."""
    from scipy.optimize import least_squares

    x, y = np.rint(seed).astype(int)
    half = 12
    if x < half or y < half:
        return None
    tile = image[y - half : y + half + 1, x - half : x + half + 1].astype(float)
    if tile.shape != (25, 25):
        return None
    rows, cols = np.mgrid[-half : half + 1, -half : half + 1]

    def residual(z):
        u, v, base, slope_x, slope_y, depth, sx, sy, shear = z
        a, b = cols - u, rows - v
        r2 = ((a - shear * b) / sx) ** 2 + (b / sy) ** 2
        model = base + slope_x * a + slope_y * b - depth * np.exp(-0.5 * r2)
        return (model - tile).ravel()

    fit = least_squares(
        residual,
        [0, 0, np.median(tile), 0, 0, 9, 3.1, 3.8, 0.4],
        bounds=(
            [-9, -9, 0, -1, -1, 1, 1.2, 1.6, -1],
            [9, 9, 255, 1, 1, 80, 5.3, 6, 1],
        ),
        loss="soft_l1",
    )
    if (
        not fit.success
        or fit.x[5] < 2
        or np.max(np.abs(fit.x[:2])) > 8.8
        or np.mean(abs(fit.fun)) > 1.2
    ):
        return None
    return [x, y] + fit.x[:2]


def seeds(q):
    """Coarse search windows for the 640 by 480 wrist camera, in pixels."""
    a = q - 17.72
    return (
        np.array([[462.0, 385.0], [474.0, 425.0]])
        + a * np.array([[5.8, 0.56], [5.24, 0.6]])
        + a**2 * np.array([[-0.014, 0.021], [-0.015, 0.025]])
    )


def groups(t, measured, free_motion):
    """Match frames to steady encoder readings. Trim both ends of each hold."""
    ts, state = measured[:, 0], measured[:, -1]
    q = np.interp(t, ts, state)
    speed = np.interp(t, ts, np.gradient(state, ts))
    steady = (abs(speed) < 1) & (q >= 7) & (q <= 27)
    loaded = np.zeros(len(t), bool)
    free = np.ones(len(t), bool)
    if not free_motion:
        for a, b in intervals(ts, state < 18):
            free &= (t < a - 0.3) | (t > b + 0.3)
            if a > ts[0]:
                loaded |= (t > a + 0.25) & (t < b - 0.25)
    for holding, mask in ((False, free), (True, loaded)):
        keep = steady & mask
        for key in np.unique(q[keep].round(2)):
            ids = np.flatnonzero(keep & (q.round(2) == key))
            if len(ids) >= 15:
                yield holding, float(q[ids].mean()), ids


def observations(label):
    folder, _, _, measured = read(label)
    rows = [
        r
        for r in map(json.loads, (folder / "frames.jsonl").read_text().splitlines())
        if r["camera"] == "wrist"
    ]
    if any(r["frame"] != i for i, r in enumerate(rows)):
        raise ValueError("Missing or reordered wrist frames")
    t = np.array([r["t"] for r in rows]) - PILOT["wrist_lag_s"]
    bins = list(groups(t, measured, label == "1"))
    index = {i: j for j, (_, _, ids) in enumerate(bins) for i in ids}
    means = np.zeros((len(bins), 150, 300))
    video = cv.VideoCapture(str(folder / "wrist.mp4"))
    try:
        for i in range(len(t)):
            ok, frame = video.read()
            if not ok or frame.shape[:2] != (480, 640):
                raise OSError(f"Missing or unexpected wrist frame {i} in {folder}")
            if i in index:
                crop = cv.cvtColor(frame[330:, 330:630], cv.COLOR_BGR2GRAY)
                means[index[i]] += crop
    finally:
        video.release()
    result = []
    for (loaded, q, ids), total in zip(bins, means, strict=True):
        # Center the search window a little farther out under load. Each
        # center is estimated from intensities, independently of the replay.
        start = seeds(q) - [330, 330] + ([5, 1] if loaded else [0, 0])
        pair = [locate(total / len(ids), uv) for uv in start]
        if all(p is not None for p in pair):
            result.append(Sample(q, loaded, t[ids], np.stack(pair) + [330, 330]))
    return result


def unloaded(samples):
    """Local quadratic image trajectory, with equal weight per jaw angle."""
    free = [s for s in samples if not s.loaded]
    q = np.array([s.q for s in free])
    if len(np.unique(q)) < 4:
        raise ValueError("At least four distinct free jaw angles are required")
    coeff = np.polynomial.polynomial.polyfit(
        q - 17, np.stack([s.uv for s in free]).reshape(-1, 4), 2
    )

    def predict(x):
        x = np.asarray(x, float)
        if np.any((x < q.min()) | (x > q.max())):
            raise ValueError("Outside the range measured in free motion")
        z = x - 17
        return (coeff[0] + z[..., None] * (coeff[1] + z[..., None] * coeff[2])).reshape(
            *x.shape, 2, 2
        )

    return predict


def interpolation_check(samples):
    """Omit each interior angle, including all frames with that reading."""
    free = [s for s in samples if not s.loaded]
    angles = sorted({s.q for s in free})
    if len(angles) < 5:
        raise ValueError("Need at least five free angles for leave-one-angle-out")
    rows = []
    for q in angles[1:-1]:
        predict = unloaded([s for s in free if s.q != q])
        observed = np.mean([s.uv for s in free if s.q == q], axis=0)
        rows.append(
            {
                "jaw_percent": q,
                "error_px": np.linalg.norm(observed - predict(q), axis=1).tolist(),
            }
        )
    return rows


def project(body, camera, k, distortion):
    """Wrist pixels of the two landmarks. Both transforms use millimeters."""
    xyz = MARKS @ body[:3, :3].T + body[:3, 3]
    rays = (xyz - camera[:3, 3]) @ camera[:3, :3]
    uv, _ = cv.projectPoints(rays, np.zeros(3), np.zeros(3), k, distortion)
    return uv[:, 0]


def trajectory(label, config, samples):
    """Track both sides of the passive joint in an independent command replay."""
    ticks = set(np.rint(np.concatenate([s.t for s in samples]) * 240).astype(int))
    k = np.array(config["wrist_K"], float)
    distortion = np.array(config["wrist_D"], float)
    out = {}
    parts = {}

    def record(sim, time):
        if not parts:
            if sim.hz != 240:
                raise ValueError("Unexpected simulation rate")
            parts.update({p.name: p for p in sim.arm.links})
        if sim.tick not in ticks:
            return

        def transform(name):
            pose = parts[name].entity.pose.to_transformation_matrix().astype(float)
            pose[:3, 3] *= 1000
            return pose

        camera = transform("gripper_link") @ sim.wrist_mount
        uv = project(transform(JAW), camera, k, distortion)
        ref = project(transform(CARRIER), camera, k, distortion)
        out[sim.tick] = (float(sim.state[-1]), uv - ref)

    replay(label, config, record, visuals=False, outline=True)
    return out


def score(samples, predict, poses):
    """Report deformation separately from the effect of encoder error."""
    errors = []
    for s in samples:
        ids = np.rint(s.t * 240).astype(int)
        q, displacement = zip(*(poses[i] for i in ids), strict=True)
        q = np.asarray(q)
        real = s.uv - predict(s.q)
        sim = np.mean(displacement, axis=0)
        total = sim + predict(q).mean(axis=0) - s.uv

        def length(a):
            return float(np.linalg.norm(a, axis=1).mean())

        errors.append(
            {
                "frames": len(ids),
                "jaw_percent": s.q,
                "sim_jaw_percent": float(q.mean()),
                "observed_shift_px": real.tolist(),
                "predicted_shift_px": sim.tolist(),
                "zero_deflection_error_px": length(real),
                "deflection_error_px": length(sim - real),
                "total_error_px": length(total),
            }
        )
    metrics = ("zero_deflection_error_px", "deflection_error_px", "total_error_px")
    counts = [r["frames"] for r in errors]
    return {
        "frames": sum(counts),
        **{
            k: float(np.average([r[k] for r in errors], weights=counts))
            for k in metrics
        },
        "groups": errors,
    }


def audit(label, predict, profiles):
    held = [s for s in observations(label) if s.loaded]
    if not held:
        raise ValueError(f"No usable loaded landmarks on take {label}")
    return {
        name: score(held, predict, trajectory(label, config, held))
        for name, config in profiles.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", nargs="*", help="Pickup labels, defaults to all five")
    args = parser.parse_args()
    labels = args.labels or PICKS
    if not set(labels).issubset(PICKS):
        parser.error(f"Expected pickup labels from {PICKS}")
    cv.setNumThreads(1)
    free = observations("1")
    predict = unloaded(free)
    print("Unloaded reference from", len(free), "angles on the free-motion take")
    OUT.mkdir(parents=True, exist_ok=True)
    checks = interpolation_check(free)
    reference = {
        "free_angles_percent": sorted(s.q for s in free),
        "interpolation": checks,
    }
    (OUT / "jaw-reference.json").write_text(
        json.dumps(reference, indent=2, allow_nan=False) + "\n"
    )
    print(
        "Largest interpolation error in pixels",
        round(max(max(r["error_px"]) for r in checks), 3),
    )
    for label in labels:
        result = audit(label, predict, {"pilot": PILOT})
        path = OUT / f"jaw-{label}.json"
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(
            label,
            path,
            {k: round(v["deflection_error_px"], 3) for k, v in result.items()},
        )


if __name__ == "__main__":
    main()
