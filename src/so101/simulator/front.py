"""TA front sensor optics shared by rendering and simulated point labels."""

import cv2
import numpy as np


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
