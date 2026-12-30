"""Forward labels and inverse RGB/segmentation sampling for the Track 1 front lens."""

import numpy as np

FRONT_MODEL = "track1-tangent-v1"

# The supplied radial polynomial turns back at r ~= 0.79 in normalized
# coordinates. Its inverse is already ill-conditioned near that maximum.
# Extend the tangent from r=0.70, keeping both position and slope continuous.
_JOIN = 0.70


def _radial(radius, distortion):
    k1, k2, _, _, k3 = distortion
    r = np.minimum(radius, _JOIN)
    r2 = r * r
    z = _JOIN**2
    slope = 1 + z * (3 * k1 + z * (5 * k2 + z * 7 * k3))
    return r * (1 + r2 * (k1 + r2 * (k2 + r2 * k3))) + (radius - r) * slope


def _tangential(x, y, distortion):
    p1, p2 = distortion[2:4]
    return (
        2 * p1 * x * y + p2 * (3 * x * x + y * y),
        p1 * (x * x + 3 * y * y) + 2 * p2 * x * y,
    )


def distort(x, y, distortion):
    """Map normalized pinhole rays to normalized sensor coordinates."""
    radius = np.hypot(x, y)
    scale = _radial(radius, distortion) / np.maximum(radius, 1e-15)
    dx, dy = _tangential(x, y, distortion)
    return x * scale + dx, y * scale + dy


def front_projection(c):
    """Fit a centered pinhole render to the inverse rays of the sampled lens."""
    if getattr(c, "front_edge_radius_px", None) is not None:
        from .front import console_projection
        return console_projection(c)
    w, h = c.width_px, c.height_px
    u = (np.arange(w, dtype=np.float32)[None, :] - c.cx_px) / c.fx_px
    v = (np.arange(h, dtype=np.float32)[:, None] - c.cy_px) / c.fy_px
    # Invert only the monotone function. Tangential offsets are small, so
    # iterating their correction converges rapidly even at the sensor edges.
    radii = np.linspace(0, 2, 4097)
    sensor = _radial(radii, c.distortion)
    if not np.all(np.diff(sensor) > 0):
        raise ValueError("Non-invertible front camera calibration")
    x, y = u, v
    # The tape fit has stronger tangential terms. Resolve the corners at
    # the shortest randomized focal length as well as the nominal one.
    iterations = 8 if max(map(abs, c.distortion[2:4])) > 0.003 else 4
    for _ in range(iterations):
        dx, dy = _tangential(x, y, c.distortion)
        a, b = u - dx, v - dy
        radius = np.hypot(a, b)
        scale = np.interp(radius, sensor, radii).astype(np.float32) / np.maximum(
            radius, 1e-15
        )
        x, y = a * scale, b * scale
    if not np.isfinite(radius).all() or radius.max() > sensor[-1]:
        raise ValueError("Front sensor exceeds the supported lens field of view")

    # Fit the full actual ray envelope, not an estimate from a handful of
    # unstable border samples. Keep a pixel of room for bilinear interpolation.
    def focal(axis, center):
        extent = np.abs(axis)
        full = extent.max()
        cropped = min(extent[0].min(), extent[-1].min())
        alpha = c.rig.projection_alpha
        return (center - 1) * (alpha / full + (1 - alpha) / cropped)

    fx, fy = focal(x.T, w / 2), focal(y, h / 2)
    sampling = np.stack((x * fx + w / 2, y * fy + h / 2), axis=-1)
    return float(fx), float(fy), sampling
