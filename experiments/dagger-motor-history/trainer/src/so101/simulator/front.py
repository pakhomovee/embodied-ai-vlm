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


def console_projection(c):
    """Use the calibrated native ray map at both collection and validation sizes."""
    width, height = c.width_px, c.height_px
    k = np.array([[c.fx_px, 0, c.cx_px], [0, c.fy_px, c.cy_px], [0, 0, 1.]])
    distortion = np.asarray(c.distortion)
    pixels = np.indices((height, width), dtype=np.float32)[::-1].transpose(1, 2, 0).copy()
    rays = source_pixels(pixels, k, distortion, c.front_edge_radius_px)
    center = np.array([width / 2, height / 2])
    # The course polynomial folds outside the calibrated circle. OpenCV's
    # crop estimate there can collapse the render to a handful of pixels.
    # Fit the full ray envelope with a pixel for interpolation on each edge.
    # This changes raster density only, preserving all calibrated sensor rays.
    focal = (center - 1) / np.max(np.abs(rays), axis=(0, 1))
    grid = (rays * focal + center).astype(np.float32)
    return float(focal[0]), float(focal[1]), grid
