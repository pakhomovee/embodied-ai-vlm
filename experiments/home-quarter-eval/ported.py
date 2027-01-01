"""Original PILOT camera effects and image transforms."""

from functools import lru_cache
import cv2
import numpy as np

STRENGTH = {"sim2real": 1.0}


def camera_effects(seed, views, profile="sim2real"):
    strength = STRENGTH.get(profile, 1.0)
    rng = np.random.default_rng([seed, 105])
    return [
        dict(
            exposure=rng.uniform(1 - 0.35 * strength, 1 + 0.35 * strength),
            balance=rng.uniform(1 - 0.18 * strength, 1 + 0.18 * strength, 3).tolist(),
            blur=rng.uniform(0.25, 1.25 * strength) if rng.random() < 0.5 else 0.0,
            sigma=rng.uniform(0, 6 * strength),
            jpeg=int(
                rng.integers(
                    {
                        "stress": 40,
                        "aggressive": 35,
                        "extreme": 25,
                        "aggressive_v5": 30,
                        "extreme_v5": 20,
                        "severe_v6": 12,
                    }.get(profile, 55),
                    96,
                )
            )
            if rng.random() < 0.5
            else 0,
        )
        for _ in range(views)
    ]


@lru_cache(maxsize=128)
def _exposure_lut(balance, exposure):
    """All possible uint8 inputs, with exactly the same per-channel highlight rolloff."""
    gain = np.array(balance, np.float32) * exposure
    levels = np.arange(256, dtype=np.float32).reshape(256, 1, 1)
    table = levels * gain
    if gain.max() > 1:
        table /= 1 + np.maximum(gain - 1, 0) * (levels / 255)
    return table


def corrupt(images, effects, seed, step):
    """Operate at model resolution, with independent sensor noise per view and frame."""
    if not effects:
        return images
    rng = np.random.default_rng([int(seed), 106, int(step)])
    out = np.empty_like(images)
    for i, (im, p) in enumerate(zip(images, effects, strict=True)):
        if p["blur"]:
            im = cv2.GaussianBlur(im, (0, 0), p["blur"])
        x = cv2.LUT(im, _exposure_lut(tuple(p["balance"]), p["exposure"]))
        x += rng.standard_normal(im.shape, dtype=np.float32) * p["sigma"]
        im = np.clip(np.rint(x), 0, 255).astype(np.uint8)
        if p["jpeg"]:
            ok, buf = cv2.imencode(
                ".jpg", im[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, p["jpeg"]]
            )
            if not ok:
                raise RuntimeError("Camera compression failed")
            im = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
        out[i] = im
    return out
