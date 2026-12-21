"""Generate and validate independent cube pose hypotheses for recorded Sort frames."""

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

from scripts.independent.jaw import baseline
from scripts.occlusion.fusion import linearize
from scripts.occlusion.masks import contour
from scripts.stereo.solver import evidence, occluder

from .replay import CENTER, SIZE, r


@dataclass
class View:
    camera: tuple
    image: np.ndarray
    observation: list
    shift: np.ndarray
    constraints: tuple

    @property
    def tolerance(self):
        return 3 if self.camera[0] == "front" else 12


def timing_shift(track, frame, delay):
    """Advance only across supported adjacent poses, never across a dropout."""
    if not delay:
        return np.zeros(3)
    neighbor = frame + (1 if delay > 0 else -1)
    if not 0 <= neighbor < len(track) or max(track[[frame, neighbor], 7]) == 3:
        return np.zeros(3)
    delta = (track[neighbor, :3] - track[frame, :3]) * 1000
    return abs(delay) * delta if np.linalg.norm(delta) <= 35 else np.zeros(3)


def make_views(cameras, arm, track, frame, images, repeated):
    views = []
    position, axes, jaw = arm
    lo, gain, bounds = baseline("sort", "left")
    for cam, image, duplicate in zip(cameras, images, repeated, strict=True):
        name, eye, rotation, focal, lens = cam
        if duplicate:
            continue
        detected = contour(cv2.split(image), True, name == "front")
        if detected is None:
            continue
        dt = r.timing("sort")[name]
        one = (name, eye[frame : frame + 1], rotation[frame : frame + 1], focal, lens)
        hand = (r.shift(position, dt)[frame], r.shift(axes, dt)[frame])
        angle = lo + gain * np.clip(r.shift(jaw, dt)[frame], *bounds)
        # Approximate search weights only. M3T uses the depth-rendered meshes.
        depth = ((hand[0] + hand[1] @ [10, 0, -98] - eye[frame]) @ rotation[frame])[2]
        shapes = occluder(hand, angle, (eye[frame], rotation[frame], focal), depth)
        ev = evidence(one, [[False, None, detected]], "green", [0], [shapes])
        views.append(View(one, image, detected, timing_shift(track, frame, dt), ev))
    return views


def seeds(views, wrist_rotation):
    poses = []
    for view in views:
        camera = view.camera
        raw = [[False, None, view.observation]]
        if camera[0] == "front":
            obs = r.observation(camera, raw, "green")
            flat, yaw, _ = r.planar(obs, 30, np.array([15.0]))
            poses.append(("overhead table", flat[0] - view.shift, yaw[0]))
            for height, rotation in itertools.product(
                [15.0, 30.0, 50.0, 75.0, 105.0, 145.0], [yaw[0], wrist_rotation]
            ):
                p = r.project_centers(obs, np.array([height]))[0]
                poses.append(("overhead ray", p - view.shift, rotation))
        poses.extend(face_seeds(view))
    # A centroid ray is ambiguous with occlusion or clipping. Try the
    # intersection as one hypothesis and let the projected cube decide.
    if len(views) == 2:
        rays, origins = [], []
        for view in views:
            _name, eye, axes, focal, _ = view.camera
            n, h, *_ = view.constraints
            uv = np.linalg.lstsq(
                n[0, :32], (h[0, :32] - np.roll(h[0, :32], 16)) / 2, rcond=None
            )[0]
            rays.append(axes[0] @ np.r_[uv / focal, 1])
            origins.append(eye[0] - view.shift)
        offset = origins[1] - origins[0]
        distances, *_ = np.linalg.lstsq(
            np.array([rays[0], -rays[1]]).T, offset, rcond=None
        )
        if min(distances) > 0:
            center = np.mean(np.array(origins) + distances[:, None] * rays, axis=0)
            for rotation in [np.eye(3), wrist_rotation]:
                poses.append(("two-view ray", center, rotation))
    return [
        (label, p, a)
        for label, p, a in poses
        if np.isfinite(p).all() and -30 < p[2] < 250
    ]


def face_seeds(view):
    """A four-corner silhouette can be one visible face. Test that hypothesis."""
    _, eye, axes, focal, _ = view.camera
    hull = np.asarray(view.observation[2], np.float32)
    perimeter = cv2.arcLength(hull, True)
    quad = cv2.approxPolyDP(hull, 0.024 * perimeter, True)[:, 0]
    if len(quad) != 4 or ((quad < 5) | (quad > np.array(SIZE) - 6)).any():
        return []
    # Invert the same native lens model used by the replay exporter.
    from .replay import source_pixels

    name, _, _, _, lens = view.camera
    if name == "front":
        old, displacement = lens
        rays = r.rebase_rays(
            source_pixels(quad, old[2], old[3], old[4]),
            old[1],
            old[0][2],
            displacement,
            plane=15,
        )
    else:
        measured = (quad - CENTER) / focal
        rays = measured.copy()
        for _ in range(12):
            rays = measured / (
                1 + lens * np.minimum((rays * rays).sum(1, keepdims=True), 0.25)
            )
    points = np.array(
        [[-15.0, 15.0, 0.0], [15.0, 15.0, 0.0], [15.0, -15.0, 0.0], [-15.0, -15.0, 0.0]]
    )
    results = []
    for ordering in [rays, rays[::-1]]:
        _, rotations, centers, _ = cv2.solvePnPGeneric(
            points,
            np.ascontiguousarray(ordering, dtype=np.float64),
            np.eye(3),
            None,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        for rv, center in zip(rotations, centers, strict=True):
            orientation = cv2.Rodrigues(rv)[0]
            for side in [-15.0, 15.0]:
                actual = eye[0] + axes[0] @ (center.ravel() + side * orientation[:, 2])
                results.append(
                    (f"{name} face IPPE", actual - view.shift, axes[0] @ orientation)
                )
    return results


def fit_candidates(views, hypotheses):
    """Fit contour support in the calibrated cameras with multiple initial poses."""
    if not views or not hypotheses:
        return []
    positions = np.array([s[1] for s in hypotheses])
    rotations = np.array([s[2] for s in hypotheses])
    positions[:, 2] = np.maximum(positions[:, 2], 15 * abs(rotations[:, 2]).sum(1))
    start = positions.copy()
    best = np.full(len(start), np.inf)
    saved_p, saved_r = positions.copy(), rotations.copy()
    for _ in range(22):
        normal = np.tile(np.diag([0.035] * 3 + [0.06] * 3), (len(start), 1, 1))
        gradient = np.zeros((len(start), 6))
        losses = []
        for view in views:
            _, eye, axes, focal, _ = view.camera
            ev = tuple(np.repeat(a, len(start), axis=0) for a in view.constraints)
            residual, jac = linearize(
                positions + view.shift, rotations, (eye, axes, focal), ev
            )
            scale = view.tolerance
            weights = ev[2] * np.where(residual > 0, ev[3], 1)
            losses.append(np.sum(weights * np.log1p((residual / scale) ** 2), axis=1))
            robust = weights / (scale**2 + residual**2)
            normal += jac.transpose(0, 2, 1) @ (robust[:, :, None] * jac)
            gradient += np.einsum("nki,nk->ni", jac, residual * robust)
        movement = positions - start
        value = (
            sum(losses) + 0.4 * np.max(losses, axis=0) + 0.003 * (movement**2).sum(1)
        )
        update = value < best
        best[update], saved_p[update], saved_r[update] = (
            value[update],
            positions[update],
            rotations[update],
        )
        gradient[:, :3] += 0.003 * movement
        step = np.linalg.solve(normal, -gradient[..., None])[..., 0]
        positions += step[:, :3].clip(-5, 5)
        rotations = r.rot(0.04 * step[:, 3:].clip(-2, 2)) @ rotations
        positions[:, 2] = np.maximum(positions[:, 2], 15 * abs(rotations[:, 2]).sum(1))
    return [
        (f"{label} fit", p, a)
        for (label, _, _), p, a in zip(hypotheses, saved_p, saved_r, strict=True)
    ]


def projected(candidate, view, shift=None):
    """Project a pose through the same calibrated native lens as stereo."""
    from .replay import pixels

    _, position, orientation = candidate
    name, eye, axes, focal, lens = view.camera
    position = position + (view.shift if shift is None else shift)
    world = r.VERTICES @ orientation.T + position
    if name == "front":
        rays = world - eye[0]
        if np.any(np.abs(rays[:, 2]) < 1e-8):
            return np.full((8, 2), np.nan)
        return pixels(eye[0] + rays * ((15 - eye[0, 2]) / rays[:, 2:]), lens[0])
    local = (world - eye[0]) @ axes[0]
    if np.min(local[:, 2]) < 10:
        return np.full((8, 2), np.nan)
    ray = local[:, :2] / local[:, 2:]
    return (
        ray * focal * (1 + lens * np.minimum((ray**2).sum(1, keepdims=True), 0.25))
        + CENTER
    )


def measure(candidate, views):
    """Missed visible area and median distance from observed contour to hull."""
    result = []
    for view in views:
        uv = projected(candidate, view)
        if not np.isfinite(uv).all() or np.max(abs(uv)) > 1e5:
            result.append((100.0, 1e3))
            continue
        poly = cv2.convexHull(uv.astype("f"))
        native = np.asarray(view.observation[1], np.int32)
        x, y, w, h = cv2.boundingRect(native)
        observed = np.zeros((h, w), np.uint8)
        supported = observed.copy()
        cv2.fillPoly(observed, [native - [x, y]], 1)
        rounded = np.rint(poly - [x, y]).astype(np.int32)
        cv2.fillConvexPoly(supported, rounded, 1)
        cv2.polylines(supported, [rounded], True, 1, 2 * view.tolerance)
        missing = 100 * (observed & (1 - supported)).sum() / observed.sum()
        samples = []
        for a, b in itertools.pairwise(np.r_[native, native[:1]]):
            samples.extend(
                np.linspace(
                    a, b, max(2, int(np.linalg.norm(a - b) / 3)), endpoint=False
                )
            )
        distances = [
            abs(cv2.pointPolygonTest(poly, tuple(p), True)) / view.tolerance
            for p in samples
            if ((p > 4) & (p < np.array(SIZE) - 5)).all()
        ]
        result.append(
            (float(missing), float(np.median(distances)) if distances else 10.0)
        )
    return np.array(result)


def objective(scores):
    loss = scores[:, 0] / 10 + scores[:, 1]
    return float(loss.mean() + loss.max())


def accepts(before, after):
    """An improvement in one camera cannot purchase a material loss in the other."""
    return bool(
        len(before) == 2
        and np.isfinite(after).all()
        and (after <= before + [0.75, 0.2]).all()
        and objective(after) < objective(before) - 0.02
    )


def physical(candidate):
    _, p, rotation = candidate
    return (
        np.isfinite(p).all() and p[2] >= 15 * abs(rotation[2]).sum() - 1 and p[2] <= 240
    )
