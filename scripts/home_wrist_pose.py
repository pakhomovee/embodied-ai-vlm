"""Offline monocular pose measurement for the isolated 29 mm Home Copy cubes.

Inputs are wrist images and camera poses from the measured arm. Neither an
expected cube pose nor a simulation trace is an input. Use mm throughout.
The pilot wrist calibration has only two nonzero radial distortion terms.
"""

import itertools

import cv2 as cv
import numpy as np
from scipy.spatial.transform import Rotation

from so101.simulator.home_copy import EDGE, REFINED

K = np.asarray(REFINED["wrist_K"])
D = np.asarray(REFINED["wrist_D"])
HALF = EDGE / 2
CORNERS = np.array(list(itertools.product([-HALF, HALF], repeat=3)))
ANGLES = np.arange(60) * (2 * np.pi / 60)
DIRECTIONS = np.stack([np.cos(ANGLES), np.sin(ANGLES)])
# Two adjoining face normals and an axis for each of the twelve cube edges.
FACE_A, FACE_B, AXIS = np.array(
    [
        [np.roll([0, a, 0], i), np.roll([0, 0, b], i), np.eye(3)[i]]
        for i in range(3)
        for a, b in itertools.product([-1, 1], repeat=2)
    ]
).transpose(1, 0, 2)
BISECTOR = FACE_A + FACE_B


def silhouette(image, color):
    """Convex hull in pixel coordinates. Skip small or truncated objects."""
    h, s, v = cv.split(cv.cvtColor(image, cv.COLOR_BGR2HSV))
    mask = {
        "red": ((h < 11) | (h > 166)) & (s > 142) & (v > 24),
        "green": (h > 39) & (h < 100) & (s > 46) & (v > 6),
        "yellow": (h >= 12) & (h <= 38) & (s > 122) & (v > 40),
        "blue": (h >= 95) & (h < 145) & (s > 92) & (v > 12),
    }[color]
    mask = cv.morphologyEx(
        mask.astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    c = max(contours, key=cv.contourArea)
    size = np.array(image.shape[1::-1])
    if cv.contourArea(c) < 1800 or np.any(c < 4) or np.any(c >= size - 4):
        return None
    return cv.convexHull(c)[:, 0].astype(float)


def project(xyz):
    """OpenCV wrist projection of points already in camera coordinates."""
    u = xyz[..., :2] / xyz[..., 2:].clip(5.0)
    r2 = np.sum(u * u, axis=-1, keepdims=True)
    f = 1 + r2 * (D[0] + D[1] * r2)
    return (u * f) @ K[:2, :2].T + K[:2, 2]


def projection_gradient(xyz, normal):
    """Pixel displacement along a given image normal per mm of XYZ motion."""
    z = xyz[..., 2:].clip(5.0)
    u = xyz[..., :2] / z
    r2 = np.sum(u * u, axis=-1, keepdims=True)
    f = 1 + r2 * (D[0] + D[1] * r2)
    w = normal @ K[:2, :2]
    w = f * w + 2 * (D[0] + 2 * D[1] * r2) * np.sum(u * w, axis=-1, keepdims=True) * u
    return np.concatenate([w, -np.sum(w * u, axis=-1, keepdims=True)], axis=-1) / z


def hull_centers(masks):
    areas, centers = [], []
    for m in masks:
        mom = cv.moments(cv.convexHull(m.astype("f")))
        areas.append(mom["m00"])
        centers.append([mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]])
    return np.array(centers), np.array(areas)


def rays(uv, camera):
    xy = cv.undistortPoints(uv[:, None, :], K, D)[:, 0]
    return (camera[:, :3, :3] @ np.c_[xy, np.ones(len(uv))][..., None])[..., 0]


def cube_in_camera(camera, poses):
    """World xyz and intrinsic ZYX degrees to camera-frame center and rotation."""
    inv = camera[:, :3, :3].transpose(0, 2, 1)
    rot = inv @ Rotation.from_euler("ZYX", poses[:, 3:], degrees=True).as_matrix()
    xyz = (inv @ (poses[:, :3] - camera[:, :3, 3])[..., None])[..., 0]
    return xyz, rot


def corners_uv(camera, poses):
    xyz, rot = cube_in_camera(camera, poses)
    return project(CORNERS @ rot.transpose(0, 2, 1) + xyz[:, None])


def support(pixels):
    # Support function of the convex silhouette sampled in 60 directions.
    return (pixels @ DIRECTIONS).max(axis=-2)


def fit_hull(camera, obs, pose):
    """Robust Gauss-Newton fit with a weak preference for an upright cube."""
    eye = np.eye(6)
    prior = np.array([0.01, 0.01, 0.01, 0.001, 0.12, 0.12])

    def error(x):
        return support(corners_uv(camera, x)) - obs

    for it in range(11):
        residual = error(pose)
        jac = np.stack(
            [(error(pose + 0.002 * d) - residual) / 0.002 for d in eye], axis=-1
        )
        w = 1 / np.sqrt(1 + (residual / max(1.75, 6.0 - it)) ** 2)
        left = jac.transpose(0, 2, 1) * w[:, None]
        rhs = (left @ residual[..., None])[..., 0]
        rhs[:, 4:] += prior[4:] * pose[:, 4:]
        step = np.linalg.solve(left @ jac + eye * prior, rhs[..., None])[..., 0]
        pose -= np.clip(step, -10.0, 10.0)
    return pose, error(pose)


def initialize(camera, masks):
    """Estimate range from apparent area, then resolve unknown yaw over 90 degrees."""
    uv, area = hull_centers(masks)
    obs = np.stack([support(m) for m in masks]) + 0.5
    depth = EDGE * np.sqrt(1.3 * K[0, 0] * K[1, 1] / area)
    origin = camera[:, :3, 3]
    initial = origin + rays(uv, camera) * depth[:, None]
    yaw = np.rad2deg(np.arctan2(camera[:, 1, 0], camera[:, 0, 0]))
    seeds, losses = [], []
    for angle in range(-40, 45, 10):
        x = np.c_[initial, yaw + angle, np.zeros((len(uv), 2))]
        pred = corners_uv(camera, x)
        ratio = support(pred).mean(1) / obs.mean(1)
        shift = uv - hull_centers(pred)[0]
        x[:, :3] = origin + rays(uv + shift, camera) * (depth * ratio)[:, None]
        seeds.append(x)
        losses.append(np.mean(np.abs(support(corners_uv(camera, x)) - obs), 1))
    # Keep two geometric candidates plus the orientation aligned with the camera.
    candidates = list(np.argsort(losses, axis=0)[:2]) + [np.full(len(obs), 4)]
    row = np.arange(len(obs))
    trials = []
    for seed in candidates:
        x, r = fit_hull(camera, obs, np.stack(seeds)[seed, row])
        score = (
            np.sqrt(r * r + 4).mean(1) + 0.005 * np.linalg.norm(x[:, 4:], axis=1) ** 1.2
        )
        trials.append((x, score))
    best = np.argmin([s for x, s in trials], axis=0)
    return np.stack([x for x, s in trials])[best, row], obs


def edge_samples(xyz, rot, n=13):
    """Sample rounded external silhouettes and lower-weight internal ridges."""
    radius = REFINED["rounding_mm"]
    eye = -(xyz[:, None] @ rot)[:, 0]
    da = eye @ FACE_A.T - HALF
    db = eye @ FACE_B.T - HALF
    frame, edge = np.nonzero((da > 0) | (db > 0))
    outside = da[frame, edge] * db[frame, edge] < 0
    # Outward silhouette normal, perpendicular to the ray and the edge axis.
    axis = AXIS[edge]
    bisector = BISECTOR[edge]
    core = bisector * (HALF - radius)
    tangent = np.cross(eye[frame] - core, axis)
    tangent *= np.where((tangent * bisector).sum(1, keepdims=True) > 0, 1.0, -1.0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True).clip(1.0e-9)
    center = core + radius * np.where(outside[:, None], tangent, bisector / np.sqrt(2))
    p = (
        center[:, None]
        + axis[:, None] * np.linspace(-0.79, 0.79, n)[None, :, None] * HALF
    )
    offset = p @ rot[frame].transpose(0, 2, 1)
    pt = offset + xyz[frame, None]
    uv = project(pt)
    normal = np.gradient(uv, axis=1)[..., ::-1] * [1, -1]
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True).clip(0.1)
    return frame, outside, pt, offset, uv, normal


def search_edges(images, frame, uv, normal, radius):
    """Subpixel offset of the nearest strong color gradient along each normal."""
    offsets = np.arange(-radius, radius + 0.1, 0.5)
    grid = uv[:, :, None] + normal[:, :, None] * offsets[None, None, :, None]
    grid = grid.reshape(-1, len(offsets), 2).astype("f")
    grad = np.zeros((len(grid), len(offsets) - 4))
    splits = np.searchsorted(frame, np.arange(len(images) + 1)) * uv.shape[1]
    for im, lo, hi in zip(images, splits[:-1], splits[1:], strict=True):
        if hi == lo:
            continue
        v = cv.remap(
            im, grid[lo:hi], None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
        ).astype(float)
        grad[lo:hi] = np.linalg.norm(v[:, 4:] - v[:, :-4], axis=-1)
    off = offsets[2:-2]
    near = grad * (1 - 0.69 * np.minimum(1.0, abs(off) / (0.68 * radius)) ** 2)
    peak = off[np.argmax(near, axis=-1)]
    w = grad * grad * np.exp(-0.5 * ((off[None] - peak[:, None]) / 1.3) ** 2)
    dist = w @ off / (1.0e-5 + w.sum(-1))
    shape = uv.shape[:2]
    return dist.reshape(shape), grad.max(-1).reshape(shape)


def rounded_support(camera, pose):
    """Approximate the silhouette of the padded inner box in pixels."""
    xyz, rot = cube_in_camera(camera, pose)
    core = CORNERS * (1 - REFINED["rounding_mm"] / HALF)
    p = core @ rot.transpose(0, 2, 1) + xyz[:, None]
    dp = projection_gradient(p[:, :, None], DIRECTIONS.T[None, None])
    return (
        project(p) @ DIRECTIONS + np.linalg.norm(dp, axis=-1) * REFINED["rounding_mm"]
    ).max(1)


def refine(images, camera, seed, obs):
    t0, r0 = cube_in_camera(camera, seed)
    t, r = t0.copy(), r0.copy()
    for it in range(12):
        frame, outer, pt, offset, uv, normal = edge_samples(t, r)
        distance, contrast = search_edges(
            images, frame, uv, normal, 8 if it < 4 else 5 if it < 7 else 4
        )
        w = np.minimum(contrast / np.where(outer, 50, 23)[:, None], 1.0) ** 1.5
        w *= np.where(outer, 1.0, 0.34)[:, None]
        w /= 1 + (distance / max(0.95, 3.5 - 0.44 * it)) ** 2
        grad = projection_gradient(pt, normal)
        jac = np.concatenate([grad, np.cross(offset, grad)], axis=-1)
        mat = np.zeros((len(t), 6, 6))
        rhs = np.zeros((len(t), 6))
        left = jac.transpose(0, 2, 1) * w[:, None]
        np.add.at(mat, frame, left @ jac)
        np.add.at(rhs, frame, (left @ distance[..., None])[..., 0])
        prior = np.array([0.035, 0.035, 0.055, 11.0, 11.0, 2.0])
        mat += np.eye(6) * prior
        rhs -= (
            prior
            * np.c_[t - t0, Rotation.from_matrix(r @ r0.transpose(0, 2, 1)).as_rotvec()]
        )
        step = np.linalg.solve(mat, rhs[..., None])[..., 0]
        t += step[:, :3].clip(-1.4, 1.4)
        r = Rotation.from_rotvec(step[:, 3:].clip(-0.075, 0.075)).as_matrix() @ r
    xyz = (camera[:, :3, :3] @ t[..., None])[..., 0] + camera[:, :3, 3]
    angles = Rotation.from_matrix(camera[:, :3, :3] @ r).as_euler("ZYX", degrees=True)
    pose = np.c_[xyz, angles]
    # HSV thresholds erode color boundaries. Separate uniform erosion from
    # shape disagreement and retain both to reject partial silhouettes.
    residual = rounded_support(camera, pose) - obs
    offset = np.median(residual, axis=1)
    error = np.abs(residual - offset[:, None]).mean(1)
    evidence = np.bincount(frame, weights=w.sum(1) * outer, minlength=len(pose))
    return pose, error, evidence, offset


def measure(images, camera, masks):
    """Try a second tilt via camera coordinates if the upright fit is ambiguous."""
    seed, obs = initialize(camera, masks)
    first = refine(images, camera, seed, obs)
    # For an oblique wrist view the same box outline can match two depth
    # orderings of its faces. Seed a second solve in the local image frame.
    view = camera[:, :3, :3] @ Rotation.from_euler("X", -150, degrees=True).as_matrix()
    alt = np.c_[seed[:, :3], Rotation.from_matrix(view).as_euler("ZYX", degrees=True)]
    alt, _ = fit_hull(camera, obs, alt)
    second = refine(images, camera, alt, obs)

    def quality(pose, error, evidence, offset):
        return evidence - 8 * error - 2 * abs(offset)

    better = quality(*second) > quality(*first) + 2
    for a, b in zip(first, second, strict=True):
        a[better] = b[better]
    return first
