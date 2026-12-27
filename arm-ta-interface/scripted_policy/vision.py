"""RGB silhouette fitting from the LeRobot cube localization experiment."""

from dataclasses import dataclass
from functools import cached_property
from itertools import product
import numpy as np
import cv2
from scipy.optimize import least_squares
from so101.simulator.wrist import OPTICAL

HALF = 0.0145
CORNERS = HALF * np.array(list(product((-1, 1), repeat=3)))
DIRECTIONS = np.array([(np.cos(a), np.sin(a)) for a in np.arange(16) * np.pi / 8])
KERNEL = np.ones((3, 3), np.uint8)
COLORS = {
    "red": ((0, 11), (169, 179)),
    "green": ((34, 84),),
    "blue": ((94, 140),),
}


@dataclass
class View:
    rgb: np.ndarray
    intrinsic: np.ndarray
    pose: np.ndarray
    silhouette_error_px: float = 1.6

    @cached_property
    def color_image(self):
        """Correct global color cast using the station's nearly neutral surfaces."""
        samples = self.rgb[::4, ::4].reshape(-1, 3).astype(np.float32)
        peak = samples.max(axis=1)
        neutral = (peak >= 12) & (peak < 250) & (samples.min(axis=1) >= 0.55 * peak)
        gain = np.ones(3)
        if neutral.sum() >= 0.05 * len(samples):
            ratios = samples[neutral] / peak[neutral, None]
            channels = np.median(ratios, axis=0)
            gain = channels.min() / channels
        balanced = np.rint(self.rgb * gain).astype(np.uint8)
        return cv2.cvtColor(balanced, cv2.COLOR_RGB2HSV)

    def project(self, points):
        optical = (points - self.pose[:3, 3]) @ self.pose[:3, :3] @ OPTICAL
        pixels = optical @ self.intrinsic.T
        return pixels[..., :2] / pixels[..., 2, None]

    def at_cube_height(self, pixel):
        optical = np.linalg.solve(self.intrinsic, [*pixel, 1])
        direction = self.pose[:3, :3] @ OPTICAL @ optical
        origin = self.pose[:3, 3]
        return (origin + direction * (HALF - origin[2]) / direction[2])[:2]


def capture(scene, camera):
    scene.update_render()
    camera.take_picture()
    rgb = np.rint(camera.get_picture("Color")[..., :3].clip(0, 1) * 255).astype(
        np.uint8
    )
    return View(
        rgb,
        camera.get_intrinsic_matrix(),
        camera.get_global_pose().to_transformation_matrix(),
    )


def contours(view, color, *, opening=True):
    hsv = view.color_image
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in COLORS[color]:
        # Hue and saturation carry the color class. Keep a small signal floor
        # to exclude pixels where quantization dominates the channel ratios.
        mask |= cv2.inRange(hsv, (lo, 76, 12), (hi, 255, 255))
    if opening:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL)
    found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(found, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(contour)
        if cv2.contourArea(contour) >= 45 and min(x, y) > 0:
            if x + w < mask.shape[1] and y + h < mask.shape[0]:
                yield contour[:, 0].astype(float) + 0.5


def support(points):
    return np.einsum("ij,kj->ik", points, DIRECTIONS).max(axis=0)


def estimates(view, color, prior=None):
    """Fit the silhouette of a known-size cube resting flat on the table."""
    fits = list(_fit_contours(view, contours(view, color), prior))
    if not fits:
        # Opening can erase the narrow corners of a small, rotated cube.
        # Retry with closing alone and require the same geometric fit.
        yield from _fit_contours(view, contours(view, color, opening=False), prior)
        return
    yield from fits


def _fit_contours(view, candidates, prior):
    for contour in candidates:
        observed = support(contour)
        midpoint = (contour.min(axis=0) + contour.max(axis=0)) / 2
        center = view.at_cube_height(midpoint) if prior is None else prior[:2]
        if not np.isfinite(center).all():
            continue

        def residual(params):
            x, y, yaw = params
            c, s = np.cos(yaw), np.sin(yaw)
            vertices = CORNERS @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            return support(view.project(vertices + [x, y, HALF])) - observed

        radius = 0.035 if prior is None else 0.018
        yaw = 0 if prior is None else prior[2]
        fits = [
            least_squares(
                residual,
                [*center, start],
                loss="soft_l1",
                f_scale=2,
                bounds=(
                    [*(center - radius), yaw - np.pi / 2],
                    [*(center + radius), yaw + np.pi / 2],
                ),
            )
            for start in (yaw, yaw + np.pi / 4)
        ]
        fit = min(fits, key=lambda result: result.cost)
        size_px = np.ptp(contour, axis=0).max()
        if np.sqrt(np.mean(fit.fun**2)) <= max(view.silhouette_error_px, 0.035 * size_px):
            yield fit.x
