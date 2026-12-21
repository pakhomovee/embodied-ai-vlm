"""Constrained Sort camera corrections, excluding every episode numbered 3 mod 5."""

import json

import cv2
import numpy as np

from scripts.diagnostic_replay import OUT, PROFILE
from scripts.fit_policy_cameras import baseline
from scripts.report_walkthroughs import metric_key, xy
from so101.config import compose_run
from so101.simulator.front import source_pixels


def solve(residual, sigma, scale):
    # IRLS on the prior-standardized optical parameters.
    sigma = np.array(sigma)
    x = np.zeros(len(sigma))
    for _ in range(25):
        r = residual(x * sigma).ravel() / scale
        jac = np.column_stack(
            [
                (residual((x + d) * sigma).ravel() / scale - r) * 1e4
                for d in np.eye(len(x)) * 1e-4
            ]
        )
        weights = (1 + r * r) ** -0.25
        dx = np.linalg.lstsq(
            np.vstack((weights[:, None] * jac, np.eye(len(x)))),
            -np.r_[weights * r, x],
            rcond=None,
        )[0]
        x = np.clip(x + dx, -2.0, 2.0)
        if np.linalg.norm(dx) < 1e-5:
            break
    return (x * sigma).tolist()


def project(points, delta):
    # Optical translation (mm), local rotation (deg), fractional focal change.
    p = (points - delta[:3]) @ cv2.Rodrigues(np.deg2rad(delta[3:6]))[0]
    return p[:, :2] / p[:, 2:] * (1 + delta[6])


def wrist(rows, side, f):
    good = []
    for r in rows:
        a, b = r["wrist_real"], r["wrist_sim"]
        if (
            r["ep"] % 5 != 3
            and r["side"] == side
            and r["dt"] <= -8
            and None not in a + b
            and min(a[2], b[2]) > 5000
            and np.isfinite(a + b).all()
            and 0.4 < a[2] / b[2] < 2.5
            and 0.06 < r["z"] < 0.35
        ):
            good.append(a + b + [1000 * r["z"]])
    arr = np.array(good)
    raw, sim, z = arr[:, :2], arr[:, 3:5], arr[:, 6:]
    points = np.c_[(sim - [320, 240]) / f, np.ones(len(sim))] * z

    def residual(d):
        delta = project(points, d) * f + [320, 240] - raw
        # Apparent side ratio is only a weak focal/depth cue for cropped silhouettes.
        size = 100 * (
            (1 + d[6]) * z[:, 0] / (z[:, 0] - d[2]) - np.sqrt(arr[:, 2] / arr[:, 5])
        )
        return np.c_[delta, size]

    return solve(residual, [2, 2, 2, 0.75, 0.75, 1, 0.025], 20)


def top(metrics, session):
    cam = compose_run(
        "sort_env",
        [
            f"setup={PROFILE}",
            f"setup.front_view={session}",
            "top_alignment@setup=archive",
        ],
    ).setup.cameras
    K = np.array([[cam.fx_px, 0, cam.cx_px], [0, cam.fy_px, cam.cy_px], [0, 0, 1.0]])
    pairs = []
    for row in metrics:
        task, ep, t, v = metric_key(row)
        if (
            task != "sort"
            or t
            or v != "front"
            or ep % 5 == 3
            or (ep < 49) != (session == "sort_A")
        ):
            continue
        for color in ("red", "green"):
            pair = [xy(row, color, s) for s in ("sim", "real")]
            if np.isfinite(pair).all():
                pairs.append(pair)
    rays = source_pixels(
        np.array(pairs), K, np.array(cam.distortion), cam.front_edge_radius_px
    )
    points = np.c_[rays[:, 0], np.ones(len(rays))] * (cam.front_height_m * 1000 - 15)

    def residual(d):
        return (project(points, d) - rays[:, 1]) * K.diagonal()[:2]

    # The archived reset renders precede the in-plane correction in cubes.yaml.
    return solve(residual, [1.5, 1.5, 1, 0.1, 0.1, 0.3, 0], 1.5)


if __name__ == "__main__":
    rows = []
    for ep in range(100):
        if ep % 5 != 3:
            rows.extend(json.loads((OUT / "static/before" / f"{ep}.json").read_text()))
    cfg = compose_run("sort_env", [f"setup={PROFILE}"]).setup
    fit = {s: wrist(rows, s, cfg.arm.ta[s].wrist_focal_px) for s in ("left", "right")}
    metrics = baseline(PROFILE)
    fit.update({s: top(metrics, s) for s in ("sort_A", "sort_B")})
    print(fit)
    (OUT / "demo.json").write_text(json.dumps(fit, indent=2))
