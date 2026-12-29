"""TA RGB calibration. Only the renderer's color, depth and albedo reach the sensor."""

from functools import lru_cache

import cv2
import numpy as np

from .sensor import _occlusion
from .wrist import OPTICAL, focus_by_depth

PROFILE = "ta-rgb-v1"
# Combined lens and angular residual in native pixels from static tape edges.
_FRONT = (-1.04, 1.20, -2.32, -1.04, -1.85, -4.84, -1.36, 6.38, 1.30, -2.16, -2.42, 1.95, 1.45)


# Offset in lens coordinates in mm, axis-angle in degrees, focal and radial residuals.
_WRISTS = {
    "left": ((-0.75, 0.14, 1.03), (-0.30, -0.013, 0.07), 19.17, 0.023),
    "right": ((-0.19, 1.0, 0.26), (0.285, 0.30, 0.95), 10.47, 0.018),
}


def wrist_optics(wrist, side):
    """A visual-only copy. The physical mount and actuator offsets are unchanged."""
    offset, rotation, focal, radial = _WRISTS[side]
    return dict(
        wrist,
        optical_side=side,
        optical_offset_mm=offset,
        optical_rotation_deg=rotation,
        wrist_focal_px=wrist["wrist_focal_px"] + focal,
        wrist_k1=wrist.get("wrist_k1", 0.0) + radial,
    )


def lens_pose(pose, wrist):
    axes = pose[:3, :3] @ OPTICAL
    rotation = cv2.Rodrigues(np.deg2rad(wrist["optical_rotation_deg"]))[0]
    result = pose.copy()
    result[:3, 3] += axes @ np.asarray(wrist["optical_offset_mm"]) * 0.001
    result[:3, :3] = axes @ rotation @ OPTICAL.T
    return result


def viewpoint(shift):
    """Common parallax correction while leaving the cube-centre plane fixed."""
    base = np.zeros(3) if shift is None else np.asarray(shift, dtype=float)
    return base + np.array([-0.00224, -0.00009, 0.00071])


def front_grid(pixels, size=(640, 480)):
    """Map output pixels into the nominal front lens before projecting the rays."""
    w, h = size
    x, y = pixels[..., 0] / (w / 2) - 1, (pixels[..., 1] / h - 0.5) * 1.5
    r = x * x + y * y
    a, b, c, d, e, f, k, g, i, j, s, t, u = _FRONT
    mapped = pixels.copy()
    mapped[..., 0] += (w / 640) * (
        a + c * x + d * y + k * x * r + g * x * x + i * x * y + j * y * y
    )
    mapped[..., 1] += (h / 480) * (
        b + e * x + f * y + k * y * r + s * x * x + t * x * y + u * y * y
    )
    return mapped


_FRONT_COLOR = np.float32(
    [[0.84, -0.173, 0.313, -8], [0.104, 0.635, 0.254, -9.42], [0.112, 0.092, 0.76, -5.91]]
)
_RIGHT_COLOR = np.float32(
    [[1.212, -0.212, 0.469, -91.92], [0.118, 0.988, 0.422, -109.09], [0.062, 0.341, 1.089, -98.14]]
)
_LEFT_COLOR = np.float32(
    [[1.563, -0.191, 0.170, -131.42], [0.059, 1.030, 0.407, -129.59], [-0.009, 0.42, 1.06, -117.74]]
)


@lru_cache(maxsize=6)
def _field(h, w, stream):
    y, x = np.indices((h, w), np.float32)
    x, y = (x / w - 0.5) * 2, (y / h - 0.5) * 2
    if stream == "front":
        # Laminate and dark tape reflect the overhead fixtures.
        center = np.exp(-((x + 0.052) ** 2 / 0.042 + (y - 0.35) ** 2 / 0.055))
        edges = np.exp(-((np.abs(x) - 0.992) ** 2 / 0.070 + (y - 0.25) ** 2 / 0.15))
        # The laminate spreads a reflection more than the dark glossy tape.
        broad = 16 * np.exp(-((x + 0.05) ** 2 / 0.036 + (y - 0.24) ** 2 / 0.074))
        bright = broad + 8 * edges - 4 * x * x
        glossy = 50 * center + 43 * edges + 7 * x * x - 7
        return 1.011 + 0.026 * y, (bright, glossy)
    if stream == "right":
        return 1 + 0.016 * x - 0.021 * y + 0.131 * x * x + 0.058 * y * y, None
    return 1 - 0.010 * x - 0.026 * y + 0.147 * x * x + 0.042 * y * y, None


def _bytes(image):
    return np.clip(np.rint(image), 0, 255).astype("uint8")


def _top(color, z):
    exposure, glint = _field(*z.shape, "front")
    rgb = cv2.transform(color, _FRONT_COLOR)
    light = exposure * (1 - 0.016 * _occlusion(z))
    surface = np.clip((z - 0.267) / 0.014, 0, 1)
    broad, glossy = glint
    diffuse = np.clip((rgb[:, :, 1].astype(np.float32) - 60) / 97, 0, 1)
    specular = (glossy + diffuse * (broad - glossy)) * surface
    result = _bytes(rgb * light[:, :, None] + specular[:, :, None])
    # Match the narrow overshoot of the real camera on high-contrast edges.
    # The much wider chroma transition is preserved independently.
    y, cr, cb = cv2.split(cv2.cvtColor(result, cv2.COLOR_RGB2YCrCb))
    smooth = cv2.GaussianBlur(y, (7, 7), 1.06)
    delta = y.astype(np.float32) - smooth
    delta -= np.clip(delta, -3.0, 3.0)
    y = cv2.add(y, delta, dtype=cv2.CV_8U)
    chroma = cv2.GaussianBlur(cv2.merge((cr, cb)), (13, 13), 1.70)
    return cv2.cvtColor(cv2.merge((y, *cv2.split(chroma))), cv2.COLOR_YCrCb2RGB)


def _wrist(color, z, stream):
    shading, _ = _field(*z.shape, stream)
    left = stream == "left"
    rgb = cv2.transform(color.astype(np.float32), _LEFT_COLOR if left else _RIGHT_COLOR)
    # A per-frame meter keeps exposure independent of the capture schedule.
    meter = cv2.cvtColor(color[4::8, 4::8], cv2.COLOR_RGB2GRAY)
    if left:
        correction = (180 - meter.mean()) * 0.207 / 40
    else:
        # Limit the effect of very dark pixels. Include highlight metering.
        level = cv2.max(meter, 80).mean()
        high = float(np.percentile(meter, 90))
        correction = 0.0134 - 0.00665 * (level - 170) - 0.00145 * (high - 190)
    exposure = np.clip(correction, -0.32, 0.35)
    near = np.clip((0.125 - z) * 20, 0, 1)
    light = (
        shading
        + np.float32(exposure)
        - (0.049 if left else 0.020) * cv2.GaussianBlur(near, (0, 0), 4)
    )
    result = _bytes(rgb * light[:, :, None])
    if left:
        return focus_by_depth(result, z, 5.6, {"near_m": 0.085, "far_m": 0.23, "far_sigma_px": 8.0})
    return _right_focus(result, z)


def _right_focus(rgb, z):
    """Interpolate in diopters between three measured focal planes in metres."""
    h, w = z.shape
    distance = np.where(z > 0, z, 0.225)
    diopter = cv2.GaussianBlur(1 / np.clip(distance, 0.095, 0.225), (0, 0), 5.5)
    near = np.clip((diopter - 1 / 0.15) / (1 / 0.095 - 1 / 0.15), 0.0, 1.0)[:, :, None]
    far = np.clip((1 / 0.15 - diopter) / (1 / 0.15 - 1 / 0.225), 0.0, 1.0)[:, :, None]
    small = cv2.resize(rgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA)

    def plane(sigma):
        return cv2.resize(cv2.GaussianBlur(small, (0, 0), sigma / 2), (w, h))

    out = near * plane(6.90) + (1 - near - far) * plane(4.48) + far * plane(2.37)
    return np.rint(out).astype("uint8")


def develop(color, depth, stream):
    # A renderer depth of zero looks beyond the modeled station into the room.
    background = depth <= 0
    if background.any():
        color = color.copy()
        color[background] = (90, 88, 90)
    if stream == "front":
        return _top(color, depth)
    return _wrist(color, depth, stream)


_LIGHT_SCALE = 1 / (255 * np.maximum(np.arange(256, dtype=np.float32) / 255, 0.025) ** (1 / 2.2))
_PENUMBRA = {"front": (6.5, 0.84), "left": (15.0, 0.28), "right": (19.0, 0.82)}


def diffuse(color, albedo, stream):
    """Approximate the penumbra of the ceiling fixture on the diffuse surfaces.

    Filter illumination at quarter resolution, preserving the albedo edges. A soft
    confidence window excludes highlights, deep shade and very dark material.
    """
    sigma, weight = _PENUMBRA[stream]
    h, w = albedo.shape
    q = cv2.cvtColor(color, cv2.COLOR_RGB2GRAY) * cv2.LUT(albedo, _LIGHT_SCALE)
    confidence = np.clip(np.minimum(q - 0.66, 1.02 - q) * 14, 0.0, 1.0)
    energy = np.clip(q, 0.761, 0.947)
    fields = cv2.merge((energy * confidence, confidence))
    small = cv2.resize(fields, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), sigma / 4)
    value, total = cv2.split(cv2.resize(small, (w, h)))
    soft = np.where(total > 0.05, value / np.maximum(total, 0.05), energy)
    gain = 1 + confidence * weight * (soft / energy - 1.0)
    # Slightly warmer reflected light in the shade.
    shade = confidence * ((0.947 - soft) / 0.186)
    return cv2.multiply(
        color, cv2.merge((gain + 0.008 * shade, gain, gain - 0.021 * shade)), dtype=cv2.CV_8U
    )


def capture(color, camera, warp, stream):
    if stream == "front":
        color = cv2.GaussianBlur(color, (5, 5), 0.55)
    z = -camera.get_picture("Position")[:, :, 2]
    a = cv2.cvtColor(camera.get_picture("Albedo"), cv2.COLOR_RGBA2GRAY)
    a = cv2.convertScaleAbs(a, alpha=255.0)
    if warp is not None:
        color = cv2.remap(color, warp, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        z = cv2.remap(z, warp, None, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)
        a = cv2.remap(a, warp, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return develop(diffuse(color, a, stream), z, stream)


def validate(station):
    cameras = station.cameras
    if cameras.visual_profile != PROFILE:
        raise ValueError(f"Unknown camera profile {cameras.visual_profile!r}")
    if (
        not cameras.high_fidelity
        or station.arm.get("ta") is None
        or (cameras.width_px, cameras.height_px) != (640, 480)
    ):
        raise ValueError("ta-rgb-v1 requires the TA high-fidelity station at 640x480")


def lighting(scene, settings):
    scene.set_timestep(1 / settings.physics_hz)
    scene.set_ambient_light([0.405, 0.395, 0.385])
    position = np.array([0.631, 0.055, 2.34])
    axis = np.array([0.26, 0.28, 0.09]) - position
    scene.add_spot_light(
        position,
        axis,
        0.59,
        0.73,
        [1.12 * np.dot(axis, axis)] * 3,
        shadow=settings.shadows,
        shadow_near=0.2,
        shadow_far=4.0,
        shadow_map_size=2048,
    )
    for direction, power in [([0.21, -0.16, -1], 0.24), ([-0.6, 0.4, -1], 0.35)]:
        scene.add_directional_light(direction, [power] * 3, shadow=False)
