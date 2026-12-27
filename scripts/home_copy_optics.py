"""Fit or audit wrist photometry using the Home Copy pilot. Requires Vulkan."""

import argparse
import json

import cv2 as cv
import numpy as np

from so101.simulator.home_copy import PHOTOMETRIC, REFINED
from so101.simulator.home_optics import (
    PARAMETERS,
    SIZE,
    features,
    illumination,
    response,
)

from .home_copy_replay import OUT, TAKES, read, replay
from .home_servo_audit import intervals
from .home_wrist_pose import silhouette

FIT_TAKES = ("1", "2", "3a")


def schedule(label, count, *, fit=False):
    """Select by time alone. Reserve extra fitting samples for the close-held object."""
    folder, meta, sent, y = read(label)
    rows = [
        r
        for r in map(json.loads, (folder / "frames.jsonl").read_text().splitlines())
        if r["camera"] == "wrist"
    ]
    if any(r["frame"] != i for i, r in enumerate(rows)):
        raise ValueError("Missing or reordered wrist frames")
    t = np.array([r["t"] for r in rows]) - REFINED["wrist_lag_s"]
    lo, hi = max(0, t[0]), min(t[-1], max(y[-1, 0], sent[-1, 0]))
    requests = lo + (hi - lo) * (np.arange(count) + 0.5) / count
    if fit and label != "1":
        holds = [(a, b) for a, b in intervals(y[:, 0], y[:, -1] < 18) if a > y[0, 0]]
        a, b = holds[0][0], holds[-1][1]
        requests = np.r_[
            requests, np.linspace(max(lo, a - 0.65), min(hi, b + 0.65), count)
        ]
    ids = np.unique(np.abs(t[:, None] - requests).argmin(0))
    indices = dict(zip(np.rint(t[ids] * 240).astype(int), ids))
    if len(indices) != len(ids):
        raise ValueError("Two selected images map to one physics tick")
    return folder, meta, indices


def decode(path, indices):
    cap = cv.VideoCapture(str(path / "wrist.mp4"))
    selected = set(indices.values())
    images = {}
    try:
        for i in range(max(selected) + 1):
            if not cap.grab():
                raise OSError(f"Missing frame {i}")
            if i in selected:
                ok, bgr = cap.retrieve()
                if not ok:
                    raise OSError(f"Cannot decode frame {i}")
                images[i] = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
    finally:
        cap.release()
    return images


def fit_samples(label):
    folder, _, frames = schedule(label, 40, fit=True)
    targets = decode(folder, frames)
    samples = []
    rng = np.random.default_rng(92)

    def sample(sim, _):
        if sim.tick not in frames:
            return
        raw, depth, clear = sim._capture("wrist", 1, wrist_light=sim.cfg["wrist_light"])
        image, fields = features(raw, clear, depth, sim.warp)
        image = cv.resize(image, SIZE, interpolation=cv.INTER_AREA)
        real = cv.resize(targets[frames[sim.tick]], SIZE, interpolation=cv.INTER_AREA)
        y, x = np.nonzero(image.mean(2) > 0.08)
        k = rng.choice(len(y), min(len(y), max(1, 6400 // len(frames))), replace=False)
        idx = y[k], x[k]
        samples.append(np.c_[image[idx], fields[idx], real[idx] / 255.0])

    replay(label, PHOTOMETRIC, sample)
    if len(samples) != len(frames):
        raise ValueError("Frame schedule exceeds replay")
    return np.vstack(samples)


def fit():
    """Robust, bounded common response. No per-take or per-color coefficients."""
    from scipy.optimize import least_squares

    data = np.vstack([fit_samples(label) for label in FIT_TAKES])
    image, fields, real = np.split(data, [3, 10], axis=1)
    # Keep colorful pixels represented despite the area covered by the white table.
    weight = np.where(
        (np.ptp(image, axis=1) > 0.15) & (np.ptp(real, axis=1) > 0.05), 2.5, 1.0
    )
    # Prior mean, scale, minimum and maximum in PARAMETERS order.
    priors = [
        (0.97, 0.08, 0.76, 1.19),  # exposure
        (0, 0.06, -0.16, 0.16),  # horizontal
        (0, 0.06, -0.14, 0.14),  # vertical
        (-0.04, 0.06, -0.17, 0),  # falloff
        (0, 0.04, -0.12, 0.12),  # depth
        (-0.1, 0.2, -0.6, 0),  # narrow
        (-0.86, 0.5, -1.65, -0.2),  # broad
        (0, 0.04, -0.2, 0.2),  # local_depth
        (0.8, 0.4, 0, 1.3),  # auto_exposure
        (0, 0.35, -0.65, 0.65),  # shadow_horizontal
        (0, 0.33, -0.65, 0.65),  # shadow_depth
        (1, 0.22, 0.3, 1.3),  # saturation
        (0.15, 0.06, 0.01, 0.265),  # black
        (1, 0.22, 0.6, 1.65),  # gamma
        (1.13, 0.13, 0.72, 1.65),  # red
        (1.19, 0.13, 0.72, 1.65),  # green
        (1.245, 0.13, 0.72, 1.65),  # blue
        (0.12, 0.28, 0, 0.68),  # chroma
    ]
    start, scale, low, high = np.array(priors).T

    def loss(x):
        p = dict(zip(PARAMETERS, x, strict=True))
        estimate = response(image, illumination(fields, p), p)
        return np.r_[
            ((estimate - real) * 255 * weight[:, None]).ravel(),
            np.tile((x - start) / scale * 7, 300),
        ]

    sol = least_squares(
        loss,
        start,
        bounds=(low, high),
        loss="soft_l1",
        f_scale=18,
        max_nfev=50,
        ftol=2.0e-6,
    )
    if not sol.success:
        raise RuntimeError(sol.message)
    return {
        "wrist_light": {
            **PHOTOMETRIC["wrist_light"],
            "response": dict(zip(PARAMETERS, sol.x.round(6).tolist(), strict=True)),
        }
    }


def edge_strength(image):
    """Median fine-to-coarse gradient ratio along high-contrast edges."""
    y = cv.cvtColor(image, cv.COLOR_RGB2GRAY).astype(np.float32)

    def strength(s):
        f = cv.GaussianBlur(y, (0, 0), s, borderType=cv.BORDER_REPLICATE)
        return cv.magnitude(cv.Sobel(f, -1, 1, 0), cv.Sobel(f, -1, 0, 1)) * 0.125

    fine, coarse = strength(0.8), strength(3.5)
    peaks = (cv.dilate(coarse, np.ones((3, 3), np.uint8)) == coarse) & (coarse > 6)
    peaks[:5] = peaks[-5:] = False
    peaks[:, :5] = peaks[:, -5:] = False
    if peaks.sum() < 10:
        return None
    return float(
        np.median(cv.dilate(fine, np.ones((5, 5), np.uint8))[peaks] / coarse[peaks])
    )


def metrics(images, color):
    real, *sim = images
    errors = [cv.absdiff(real, image) for image in sim]
    hull = silhouette(cv.cvtColor(real, cv.COLOR_RGB2BGR), color) if color else None
    block = None
    if hull is not None:
        mask = cv.fillConvexPoly(
            np.zeros(real.shape[:2], np.uint8), np.int32(hull), 255
        )
        block = [float(np.mean(cv.mean(err, mask=mask)[:3])) for err in errors]
    return {
        "rgb": [float(e.mean()) for e in errors],
        "cube": block,
        "edge": [edge_strength(image) for image in images],
    }


def audit(label, count):
    folder, meta, frames = schedule(label, count)
    real = decode(folder, frames)
    legacy = {}
    rows = []

    baseline = []
    color = meta["trial"]["color"] if label != "1" else None

    def state(sim):
        blocks = [cube.pose.to_transformation_matrix().ravel() for cube in sim.cubes]
        return np.concatenate([sim.arm.get_qpos(), *blocks])

    def capture(sim, _):
        baseline.append(state(sim))
        if sim.tick in frames:
            legacy[sim.tick] = sim.render("wrist")

    def compare(sim, t):
        if not np.array_equal(state(sim), baseline[sim.tick]):
            raise ValueError(f"Rendering changed the physics at {sim.tick}")
        if sim.tick in frames:
            i = frames[sim.tick]
            images = real.pop(i), legacy.pop(sim.tick), sim.render("wrist")
            rows.append({"frame": int(i), "t": t, **metrics(images, color)})

    replay(label, REFINED, capture)
    replay(label, PHOTOMETRIC, compare)
    if real or legacy or len(rows) != len(frames):
        raise ValueError("Incomplete replay")
    summary = {"frames": len(rows), "ticks": len(baseline)}
    for field in ("rgb", "cube", "edge"):
        values = [
            r[field] for r in rows if r[field] is not None and None not in r[field]
        ]
        summary[field] = np.mean(values, 0).round(3).tolist() if values else None
        summary[field + "_frames"] = len(values)
    return {"take": label, "summary": summary, "frames": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("takes", nargs="*", default=list(TAKES))
    parser.add_argument(
        "--fit", action="store_true", help="Write a candidate to output only"
    )
    parser.add_argument("--frames", type=int, default=60)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("At least one frame is required")
    OUT.mkdir(exist_ok=True, parents=True)
    if args.fit:
        path = OUT / "home_copy_photometric.json"
        path.write_text(json.dumps(fit(), indent=2) + "\n")
        print(path)
        return
    for label in args.takes:
        result = audit(label, args.frames)
        (OUT / f"optics-{label}.json").write_text(json.dumps(result, indent=2) + "\n")
        print(label, result["summary"], flush=True)


if __name__ == "__main__":
    main()
