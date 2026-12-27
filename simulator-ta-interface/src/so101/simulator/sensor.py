"""Station sensor response. Only rendered buffers and fixed optics are used at runtime."""

from functools import lru_cache

import cv2
import numpy as np


@lru_cache(maxsize=4)
def _field(h, w):
    # Broad off-axis falloff and a soft reflection of overhead lighting on
    # the laminate. The field is fixed in normalized image coordinates.
    y, x = np.indices((h, w), np.float32)
    x = x / w - 0.5
    y = y / h - 0.5
    return (0.988 + 0.102 * y - 0.055 * x * x), np.exp(
        -((x + 0.05) ** 2 / 0.020 + (y - 0.20) ** 2 / 0.011)
    )


def _occlusion(depth):
    """Approximate short-range ambient occlusion using paired depth taps."""
    z = np.ascontiguousarray(depth[::2, ::2])
    h, w = z.shape
    pad = cv2.copyMakeBorder(z, 10, 10, 10, 10, cv2.BORDER_REPLICATE)
    shade = np.zeros_like(z)
    for r in (2, 5, 10):
        for dx, dy in ((r, 0), (0, r), (r, r), (r, -r)):
            a = z - pad[10 + dy : 10 + dy + h, 10 + dx : 10 + dx + w]
            b = z - pad[10 - dy : 10 - dy + h, 10 - dx : 10 - dx + w]
            fade = np.maximum(0, 1 - np.maximum(abs(a), abs(b)) / 0.060)
            shade += np.clip((a + b) / (0.0015 * r) - 0.12, 0, 1) * fade
    return cv2.resize(cv2.GaussianBlur(shade, (5, 5), 0.9), depth.shape[::-1])


def top_response(rgb, depth, *, uncorrected):
    field, glint = _field(*depth.shape)
    light = field * (0.944 if uncorrected else 1.0)
    light = light * (1 - 0.025 * _occlusion(depth))
    # Limit the specular component to the tabletop and its markings.
    surface = np.clip((depth - 0.344) / 0.028, 0, 1)
    white = rgb[:, :, 1].astype(np.float32) / 255
    reflection = surface * glint * (50 - 48 * white)
    out = (rgb.astype(np.float32) - 12) * light[:, :, None] * 1.062 + reflection[
        :, :, None
    ]
    return np.rint(out).clip(0, 255).astype("uint8")


def wrist_response(rgb, depth, *, left, uncorrected):
    # Estimate exposure from the sensor itself, with bounded gain. Keep
    # this stateless so the same observation is independent of viewer use.
    small = rgb[::8, ::8]
    level = float(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).mean())
    if uncorrected:
        black, white, baseline = 47, 212, 182
    elif left:
        black, white, baseline = 26, 185, 158
    else:
        black, white, baseline = 23, 217, 174
    gain = np.clip(0.985 + (baseline - level) * 0.002, 0.86, 1.12)
    high = 190 if left else 222
    curve = np.interp(
        np.arange(256),
        [0, black, white * 0.70, white, 255],
        [0, 2, high * 0.66, high, 255],
    )
    lut = np.rint(curve * gain).clip(0, 255).astype("uint8")
    out = cv2.LUT(rgb, lut)
    # Foreground jaw surfaces receive less diffuse light than the table.
    near = np.clip((0.125 - depth) * 20, 0, 1)
    shade = 1 - 0.08 * cv2.GaussianBlur(near, (0, 0), 4)
    return np.rint(out * shade[:, :, None]).clip(0, 255).astype("uint8")
