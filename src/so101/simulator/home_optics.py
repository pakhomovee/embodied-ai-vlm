"""Photometric calibration for the home wrist camera, with no scene labels.

All camera inputs are predictions from the renderer. The broad light term acts
on visibility only. Decals, tape and finger edges stay at native resolution.
"""

import cv2 as cv
import numpy as np

SIZE = (160, 120)
PARAMETERS = (
    "exposure",
    "horizontal",
    "vertical",
    "falloff",
    "depth",
    "narrow",
    "broad",
    "local_depth",
    "auto_exposure",
    "shadow_horizontal",
    "shadow_depth",
    "saturation",
    "black",
    "gamma",
    "red",
    "green",
    "blue",
    "chroma",
)


def features(shaded, clear, depth, warp):
    """Return clear RGB and low-resolution illumination fields in lens coordinates."""

    def distort(image):
        return cv.remap(
            image, warp, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE
        )

    def shrink(image):
        return cv.resize(image, SIZE, interpolation=cv.INTER_AREA)

    def blur(image, sigma):
        return cv.GaussianBlur(image, (0, 0), sigma, borderType=cv.BORDER_REPLICATE)

    image = distort(clear)
    raw = shrink(image)
    light = raw.sum(axis=2)
    shade = ((light - shrink(distort(shaded)).sum(axis=2)) / (light + 0.022)).clip(0, 1)
    z = shrink(distort(depth))
    z[z < 0.001] = 0.5
    near = ((0.133 - z) / 0.060).clip(-1, 1)
    v, u = np.meshgrid(
        np.linspace(-1, 1, SIZE[1], dtype=np.float32),
        np.linspace(-1, 1, SIZE[0], dtype=np.float32),
        indexing="ij",
    )
    # Bounded global metering. No exposure state carrying over from previous views.
    meter = np.full_like(near, raw.mean() - 0.68 - 0.72 * (shade.mean() - 0.13))
    fields = np.stack(
        (u, v, near, blur(shade, 1), blur(shade, 18), blur(near, 13), meter), -1
    )
    return image, fields


def illumination(fields, p):
    u, v, near, penumbra, diffuse, local, meter = np.moveaxis(fields, -1, 0)
    return (
        p["exposure"]
        + u * p["horizontal"]
        + v * p["vertical"]
        + (u * u + 0.3 * v * v) * p["falloff"]
        + near * p["depth"]
        + penumbra * p["narrow"]
        + local * p["local_depth"]
        + diffuse * (p["broad"] + u * p["shadow_horizontal"] + near * p["shadow_depth"])
        - (meter * p["auto_exposure"]).clip(-0.14, 0.14)
    ).clip(0.15, 1.25)


def response(image, light, p):
    """Apply a common sensor curve to every surface, including the arm and background."""
    # Planar arithmetic avoids costly per-pixel channel reductions. Calibration
    # also accepts a flat table of RGB samples, with float64 arithmetic.
    r, g, b = cv.split(image) if image.ndim == 3 else image.T
    chroma = np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)
    scale = 1 - p["chroma"] * chroma
    weights = (1 - p["saturation"]) * np.array([0.299, 0.587, 0.114], dtype=image.dtype)
    base = r * weights[0] + g * weights[1] + b * weights[2]

    def channel(value, gain):
        signal = (base + value * p["saturation"]) * light
        np.maximum(signal, 0.0005, out=signal)
        np.power(signal, p["gamma"], out=signal)
        signal -= p["black"]
        np.maximum(signal, 0, out=signal)
        signal += 0.04
        signal *= gain
        signal *= scale
        return signal

    rgb = (channel(r, p["red"]), channel(g, p["green"]), channel(b, p["blue"]))
    return cv.merge(rgb) if image.ndim == 3 else np.column_stack(rgb)


def wrist_rgb(shaded, clear, depth, warp, calibration):
    image, fields = features(shaded, clear, depth, warp)
    p = calibration["response"]
    light = cv.resize(illumination(fields, p), image.shape[1::-1])
    rgb = response(image, light, p)
    return (
        cv.GaussianBlur(rgb, (7, 7), calibration["sigma_px"]).clip(0, 1) * 255
    ).astype(np.uint8)
