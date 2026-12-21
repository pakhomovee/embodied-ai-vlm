"""Known-pose checks independent of the DEMO measurements. No image noise."""

import json

import numpy as np

from scripts.phase4.reconstruct import DIR, OUT, VERTICES, angle, rot, solve


def exercise(*, temporal=False):
    n = 120
    u = np.linspace(0, 1, n)
    P = np.tile([260.0, 300.0, 450.0], (n, 1))
    axes = np.tile(np.diag([1.0, -1.0, -1.0]), (n, 1, 1))
    result = {}
    for mode in ("sliding", "lifting", "occlusion"):
        z = (
            15 + np.clip((u - 0.35) * 300, 0, 85)
            if mode == "lifting"
            else np.full(n, 15)
        )
        x = np.c_[225 + 70 * u, 270 + 20 * np.sin(3 * u), z]
        R = rot(np.c_[0 * u, 0 * u, 0.8 * u])
        # Gripper center prior deliberately misses measured object by 3 mm in X.
        tool = x + [3.0, 0, 0]
        gripper = tool - axes @ np.array([14, 0, -98])
        arms = {
            "right": (
                gripper,
                axes,
                np.where((mode == "lifting") & (u > 0.30), 31.0, 46.0),
            )
        }
        observations = []
        for i, (p, f) in enumerate([(P, 570.0), (x + [5.0, -4.0, 150.0], 1200.0)]):
            pts = VERTICES @ R.transpose(0, 2, 1) + x[:, None, :]
            local = np.einsum("ntk,nkj->ntj", pts - p[:, None], axes)
            uv = local[:, :, :2] * f / local[:, :, 2:]
            scores = (uv @ DIR).max(1)
            area = np.ptp(uv[:, :, 0], axis=1) * np.ptp(uv[:, :, 1], axis=1)
            if mode == "occlusion":
                area[40:55] = 0
                scores[40:55] = 0
            observations.append(
                (
                    p,
                    axes,
                    f,
                    scores,
                    np.ones_like(scores, bool),
                    area,
                    np.zeros(n, bool),
                )
            )
        pred, U, quality, *_ = solve(observations, arms, delay=0, temporal=temporal)
        visible = observations[0][5] > 0
        result[mode] = {
            "visible": int(visible.sum()),
            "position_mm": np.percentile(
                np.linalg.norm(pred[visible] - x[visible], axis=1), [50, 90, 100]
            ).tolist(),
            "orientation_deg": np.percentile(
                np.rad2deg(angle((U @ R.transpose(0, 2, 1))[visible])), [50, 90, 100]
            ).tolist(),
            "occluded_grades": quality[~visible].tolist(),
        }
    return result


if __name__ == "__main__":
    a = exercise()
    print(a)
    (OUT / "synthetic-motion.json").write_text(json.dumps(a, indent=2))
