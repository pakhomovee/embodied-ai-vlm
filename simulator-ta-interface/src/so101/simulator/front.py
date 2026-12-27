"""TA front sensor optics shared by rendering and simulated point labels."""

import cv2
import numpy as np


def calibrated_rays(pixels, intrinsic, distortion):
    """Invert the measured lens polynomial for real silhouettes (OpenCV 4 and 5)."""
    points = np.asarray(pixels, dtype=float).reshape(-1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 60, 1e-10)
    if hasattr(cv2, "undistortPointsIter"):
        return cv2.undistortPointsIter(points, intrinsic, distortion, None, None, criteria)[:, 0]
    return cv2.undistortPoints(points, intrinsic, distortion, criteria=criteria)[:, 0]


def source_pixels(pixels, intrinsic, distortion, radius_px=None, projection=None):
    """Map sensor pixels to pinhole coordinates, or normalized rays without P.

    The course polynomial turns back near 316 px. Past the chosen radius,
    continue each ray with its last one-pixel slope, including tangential
    distortion. The original OpenCV samples inside the circle stay unchanged.
    """
    def sample(points):
        return cv2.undistortPoints(
            points.reshape(-1, 1, 2), intrinsic, distortion, P=projection
        ).reshape(points.shape)

    if radius_px is None:
        return sample(pixels)
    if radius_px <= 1:
        raise ValueError("The continuation radius must exceed one pixel")
    center = intrinsic[:2, 2]
    delta = pixels - center
    radius = np.linalg.norm(delta, axis=-1)
    outside = radius > radius_px
    result = np.empty_like(pixels)
    if not outside.all():
        result[~outside] = sample(pixels[~outside])
    if outside.any():
        direction = delta[outside] / radius[outside, None]
        end = sample((center + radius_px * direction).astype(pixels.dtype))
        prev = sample((center + (radius_px - 1) * direction).astype(pixels.dtype))
        result[outside] = end + (radius[outside, None] - radius_px) * (end - prev)
    return result


def sensor_pixel(ray, intrinsic, distortion, radius_px):
    """Invert the *rendered* ray map for a normalized pinhole point label."""
    center = intrinsic[:2, 2]
    delta = np.asarray(ray) * intrinsic.diagonal()[:2]
    pixel = center + delta * min(1., radius_px / max(np.linalg.norm(delta), 1.))
    # A pinhole initial guess avoids the non-monotone polynomial's outer root.
    probes = np.array([[0., 0.], [0.01, 0.], [0., 0.01]])
    for _ in range(8):
        rays = source_pixels(pixel + probes, intrinsic, distortion, radius_px)
        residual = rays[0] - ray
        if np.linalg.norm(residual) < 1e-8:
            break
        jacobian = (rays[1:] - rays[0]).T / 0.01
        pixel -= np.linalg.solve(jacobian, residual)
    return pixel


def rebase_rays(uv, axes, height, shift, plane=0.015):
    """Move the virtual eye while preserving all intersections at cube-center height.

    axes maps OpenCV directions to world. Distances are in metres.
    Invert by passing the new height and negating the world displacement.
    """
    shift = np.asarray(shift, dtype=float)
    axes = np.asarray(axes, dtype=float)
    if shift.shape != (3,) or not np.isfinite(shift).all() or min(height, height + shift[2]) <= plane:
        raise ValueError("Invalid overhead camera displacement")
    ray = np.concatenate((uv, np.ones_like(uv[..., :1])), axis=-1)
    # The normalized point on the old ray has depth (plane-height)/world_z.
    local = ray - (ray @ axes[2])[..., None] * (shift @ axes) / (plane - height)
    if np.any(local[..., 2] <= 0):
        raise ValueError("Rebased ray behind camera")
    return (local[..., :2] / local[..., 2:]).astype(uv.dtype)
