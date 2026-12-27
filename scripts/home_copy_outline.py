"""Estimate the planar pose of a resting pilot cube from a single phone frame.

The color centroid includes a variable amount of the vertical sides. Fit the
silhouette of the known 29 mm solid instead. Used at reset and independently
for scoring, never for feedback to the simulation.
"""

import cv2 as cv
import numpy as np

from so101.simulator.home_copy import EDGE


def project_outline(pose, h, eye):
    """Project eight vertices, using the actual table homography for each ray."""
    x, y, angle = pose
    c, s = np.cos(angle), np.sin(angle)
    xy = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) @ [[c, s], [-s, c]]
    base = xy * (EDGE / 2) + [x, y]
    top = eye[:2] + (base - eye[:2]) / (1 - EDGE / eye[2])
    return cv.perspectiveTransform(np.vstack([base, top])[None], h)[0]


def fit_outline(image, h, eye, seed):
    """Refine (x mm, y mm, yaw degrees) near a coarse color detection.

    Follow high-contrast edges normal to the projected outline. Exclude the
    corners, where the real block is rounded. Reject unobservable or large
    steps rather than fitting shadows or hallucinating an unseen cube.
    """
    pose = np.array([seed[0], seed[1], np.deg2rad(seed[2])])
    start = pose.copy()
    along = np.linspace(0.11, 0.89, 21)[:, None]
    across = np.arange(-4, 4.1, 0.125)
    offsets = across[6:-6]

    for iteration in range(10):
        uv = project_outline(pose, h, eye)
        ids = cv.convexHull(uv.astype(np.float32), returnPoints=False).ravel()
        ends = np.roll(ids, -1)
        edges = uv[ends] - uv[ids]
        length = np.linalg.norm(edges, axis=1)
        keep = length > 20  # short foreshortened sides have unreliable gradients
        if keep.sum() < 3:
            raise ValueError("Cube outline is too small to measure")
        ids, ends = ids[keep], ends[keep]
        normal = edges[keep, ::-1] * [1, -1] / length[keep, None]
        normal = np.repeat(normal, len(along), axis=0)

        def sample(points, ids=ids, ends=ends):
            return (
                points[ids, None] * (1 - along) + points[ends, None] * along
            ).reshape(-1, 2)

        xy = sample(uv)
        grid = (xy[:, None] + across[None, :, None] * normal[:, None]).astype(
            np.float32
        )
        rgb = cv.remap(image, grid, None, cv.INTER_CUBIC).astype(float)
        gradient = np.linalg.norm(rgb[:, 12:] - rgb[:, :-12], axis=2)
        width = max(1.8, 3 - 0.5 * iteration)
        prior = 1 - 0.65 * np.minimum(abs(offsets) / width, 1) ** 2
        peak = offsets[(gradient * prior).argmax(1)]
        weights = gradient**2 * np.exp(-(((offsets - peak[:, None]) / 0.94) ** 2))
        distance = (weights @ offsets) / (weights.sum(1) + 1e-6)

        # Point-to-line residuals with robust weights and a numerical Jacobian.
        jac = np.column_stack(
            [
                ((sample(project_outline(pose + delta, h, eye)) - xy) * normal).sum(1)
                / 1e-4
                for delta in np.eye(3) * 1e-4
            ]
        )
        scale = max(0.45, 1.8 - 0.25 * iteration)
        confidence = np.minimum(1, gradient.max(1) / 50) / (1 + (distance / scale) ** 2)
        step, _, rank, _ = np.linalg.lstsq(
            jac * confidence[:, None], distance * confidence, rcond=None
        )
        if rank != 3:
            raise ValueError("Insufficient contrast for cube pose")
        pose += step
        if (
            np.linalg.norm(pose[:2] - start[:2]) > 6
            or abs(pose[2] - start[2]) > np.pi / 8
        ):
            raise ValueError("Inconsistent cube outline and color detection")
        if abs(step).max() < 0.001:
            break

    pose[2] = (np.rad2deg(pose[2]) + 45) % 90 - 45
    return pose.round(1)
