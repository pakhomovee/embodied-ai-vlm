"""Find the course cubes in the front camera and place them on the table.

Deployable: uses only the RGB front frame and the station's documented camera
calibration (intrinsics, the five distortion coefficients and the mount pose in
``configs/setup/track1.yaml``), never simulator object state. The simulator renders the
front view through the same lens model, so the same code applies to a real frame once the
real mount pose and colour thresholds are checked.

Method: threshold each colour in HSV, keep the largest blob, split it into the brighter
top face and the darker sides (the scene is lit from above), undistort the top-face
outline with the lens model, intersect those rays with the plane of the top face, and
take the centre of the projected outline and the yaw of its edges (modulo 90 degrees).
"""
from dataclasses import dataclass

import cv2
import numpy as np
import sapien

try:  # The simulator's front-lens model, where it defines one (tangent-extended polynomial).
    from so101.simulator import lens as LENS
except ImportError:  # Older simulator: plain OpenCV polynomial distortion.
    LENS = None

CUBE = 0.03

# Hue in OpenCV's 0-179 scale. Red wraps around 0.
# Saturation floor 45: real lit faces read as washed-out pink (S down to ~60) while the
# course table stays near S = 3 (measured on the TA console sample).
COLOURS = {
    "red": [((0, 45, 70), (9, 255, 255)), ((168, 45, 70), (179, 255, 255))],
    "green": [((35, 45, 50), (85, 255, 255))],
    "yellow": [((16, 90, 70), (34, 255, 255))],
    "blue": [((95, 60, 40), (130, 255, 255))],
}
MIN_PIXELS = 60
MIN_OVERLAP = 0.8   # below this the silhouette fit is ignored (e.g. a partly hidden cube)
MAX_FIT_SHIFT_M = 0.005  # nor is a fit that moved farther than this from the top-face estimate
SURE_OVERLAP = 0.95      # unless it matches the blob this well: then the top face was misjudged
SIDE_CONTRAST = 18  # V-channel gap between lit top face and walls before splitting them


@dataclass
class Detection:
    xy: np.ndarray        # centre of the top face, world metres
    yaw: float            # an edge direction of the top face, radians in [-pi/4, pi/4)
    pixels: int           # area of the colour blob
    top_pixels: int       # area attributed to the top face
    image_xy: np.ndarray  # blob centroid in the image
    overlap: float = 0.0  # intersection over union of the fitted cube outline and the blob
    region: np.ndarray = None  # filled outline of the blob, a boolean image


class FrontCamera:
    """Pixel-to-table geometry for the station's front camera."""

    def __init__(self, station):
        c = station.cameras
        self.k = np.array([[c.fx_px, 0, c.cx_px], [0, c.fy_px, c.cy_px], [0, 0, 1.0]])
        self.distortion = np.asarray(c.distortion, dtype=float)
        position = [c.front_from_near_m, station.layout.working_width_m - c.front_from_left_m,
                    c.front_height_m]
        self.pose = sapien.Pose(position, c.front_orientation_wxyz)
        self.rotation = self.pose.to_transformation_matrix()[:3, :3]
        self.position = np.asarray(position, dtype=float)

    def _undistort(self, normal):
        """Distorted normalized sensor coordinates to pinhole rays (N x 2)."""
        if LENS is None:
            points = (normal * [self.k[0, 0], self.k[1, 1]] + self.k[:2, 2]).reshape(-1, 1, 2)
            return cv2.undistortPoints(points, self.k, self.distortion).reshape(-1, 2)
        # Same inversion as the renderer: the monotone radial part by table lookup, then a
        # few fixed-point steps for the small tangential terms.
        radii = np.linspace(0, 2, 4097)
        sensor = LENS._radial(radii, self.distortion)
        u, v = normal[:, 0], normal[:, 1]
        x, y = u, v
        for _ in range(6):
            dx, dy = LENS._tangential(x, y, self.distortion)
            a, b = u - dx, v - dy
            radius = np.hypot(a, b)
            scale = np.interp(radius, sensor, radii) / np.maximum(radius, 1e-15)
            x, y = a * scale, b * scale
        return np.column_stack([x, y])

    def rays(self, pixels):
        """World directions through image pixels (N x 2, distorted image coordinates)."""
        pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
        normal = (pixels - self.k[:2, 2]) / [self.k[0, 0], self.k[1, 1]]
        normal = self._undistort(normal)
        # OpenCV camera axes (x right, y down, z forward) to SAPIEN's (x forward, y left, z up).
        local = np.column_stack([np.ones(len(normal)), -normal[:, 0], -normal[:, 1]])
        return local @ self.rotation.T

    def to_plane(self, pixels, height):
        """Intersect pixel rays with the horizontal plane z = ``height``; returns N x 2."""
        rays = self.rays(pixels)
        scale = (height - self.position[2]) / rays[:, 2]
        return (self.position + rays * scale[:, None])[:, :2]

    def to_pixel(self, points):
        """Project world points (N x 3) into the distorted image."""
        world = np.asarray(points, dtype=float).reshape(-1, 3) - self.position
        local = world @ self.rotation
        x, y = -local[:, 1] / local[:, 0], -local[:, 2] / local[:, 0]
        if LENS is None:
            cv_points = np.column_stack([x, y, np.ones(len(x))])
            pixels, _ = cv2.projectPoints(cv_points, np.zeros(3), np.zeros(3), self.k, self.distortion)
            return pixels.reshape(-1, 2)
        u, v = LENS.distort(x, y, self.distortion)
        return np.column_stack([u, v]) * [self.k[0, 0], self.k[1, 1]] + self.k[:2, 2]


def colour_mask(rgb, colour):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for low, high in COLOURS[colour]:
        mask |= cv2.inRange(hsv, np.array(low), np.array(high))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)), hsv


def silhouette(camera, xy, yaw, base, offset, size):
    """Filled outline of a 3 cm cube (centre ``xy``, edge yaw, bottom at ``base``) in an image crop."""
    c, s = np.cos(yaw), np.sin(yaw)
    half = CUBE / 2
    corners = np.array([[xy[0] + c * dx - s * dy, xy[1] + s * dx + c * dy, base + dz]
                        for dx in (-half, half) for dy in (-half, half) for dz in (0.0, CUBE)])
    pixels = camera.to_pixel(corners) - offset
    canvas = np.zeros(size, np.uint8)
    cv2.fillConvexPoly(canvas, cv2.convexHull(np.round(pixels * 4).astype(np.int32)), 1, shift=2)
    return canvas


def fit_silhouette(camera, blob, xy, yaw, base):
    """Refine a cube's centre and yaw so its projected outline best overlaps ``blob``.

    ``blob`` is the cube's filled colour region (the convex hull, so printed markings do not
    matter). Coordinate search over x, y and yaw, maximising intersection over union.
    """
    ys, xs = np.nonzero(blob)
    pad = 25
    x0, y0 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
    x1, y1 = min(xs.max() + pad, blob.shape[1]), min(ys.max() + pad, blob.shape[0])
    target = blob[y0:y1, x0:x1].astype(bool)
    offset, size = np.array([x0, y0]), target.shape

    def score(params):
        model = silhouette(camera, params[:2], params[2], base, offset, size).astype(bool)
        union = np.count_nonzero(model | target)
        return np.count_nonzero(model & target) / union if union else 0.0

    params = np.array([xy[0], xy[1], yaw], dtype=float)
    best = score(params)
    for step_m, step_yaw in ((0.002, np.deg2rad(4)), (0.001, np.deg2rad(2)),
                             (0.0005, np.deg2rad(1)), (0.00025, np.deg2rad(0.5))):
        improved = True
        while improved:
            improved = False
            for axis, step in ((0, step_m), (1, step_m), (2, step_yaw)):
                for sign in (-1, 1):
                    trial = params.copy()
                    trial[axis] += sign * step
                    value = score(trial)
                    if value > best + 1e-6:
                        params, best, improved = trial, value, True
    return params[:2], float(params[2]), best


def detect(rgb, camera, colour, top_height=CUBE, exclude=None):
    """Locate the largest ``colour`` cube. ``top_height`` is the top face's height above the table.

    ``exclude`` is an optional boolean image mask of pixels to ignore (e.g. the gripper).
    Returns a Detection or None.
    """
    mask, hsv = colour_mask(rgb, colour)
    if exclude is not None:
        mask[exclude] = 0
    # Join faces split by a bright edge or a printed marking before choosing the blob.
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(joined)
    if count < 2:
        return None
    blob = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[blob, cv2.CC_STAT_AREA])
    if area < MIN_PIXELS:
        return None
    region = labels == blob
    # Fill printed markings (white letters and digits) inside the cube's outline.
    contours, _ = cv2.findContours(region.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros(region.shape, np.uint8)
    cv2.drawContours(filled, [cv2.convexHull(max(contours, key=cv2.contourArea))], -1, 1, -1)
    region = filled > 0
    painted = region & (mask > 0)
    value = hsv[..., 2].astype(np.float32)
    inside = value[painted]
    threshold, _ = cv2.threshold(inside.astype(np.uint8).reshape(-1, 1), 0, 255,
                                 cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright, dark = inside[inside >= threshold], inside[inside < threshold]
    face_mask = region.astype(np.uint8)
    # Seen from the side, the top face is lit brighter than the walls. Seen almost from
    # above there are no walls, and the split would only cut the face's markings.
    if len(dark) > 0.15 * len(inside) and len(bright) > 0.25 * len(inside) and \
            bright.mean() - dark.mean() > SIDE_CONTRAST:
        top = region & ((value >= threshold) | (mask == 0))
        top = cv2.morphologyEx(top.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        parts, top_labels, top_stats, _ = cv2.connectedComponentsWithStats(top)
        if parts >= 2:
            face = 1 + int(np.argmax(top_stats[1:, cv2.CC_STAT_AREA]))
            face_mask = (top_labels == face).astype(np.uint8)
    contours, _ = cv2.findContours(face_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    hull = cv2.convexHull(outline.astype(np.float32)).reshape(-1, 2)
    world = camera.to_plane(hull, top_height).astype(np.float32)
    (cx, cy), (w, h), angle = cv2.minAreaRect(world * 1000)  # millimetres for stable rounding
    moments = cv2.moments(world * 1000)
    if moments["m00"] > 0:
        centre = np.array([moments["m10"], moments["m01"]]) / moments["m00"] / 1000
    else:
        centre = np.array([cx, cy]) / 1000
    yaw = (np.deg2rad(angle) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    # Refine with the whole silhouette: the top-face estimate seeds a model fit that uses
    # every cube pixel, so it does not depend on how the faces are lit.
    fitted, fitted_yaw, overlap = fit_silhouette(camera, region, centre, yaw, top_height - CUBE)
    # A truncated or merged blob can pull the fit away; then keep the top-face estimate.
    if overlap > SURE_OVERLAP or (
            overlap > MIN_OVERLAP and np.linalg.norm(fitted - centre) < MAX_FIT_SHIFT_M):
        centre = fitted
        yaw = (fitted_yaw + np.pi / 4) % (np.pi / 2) - np.pi / 4
    return Detection(centre, float(yaw), area, int(face_mask.sum()), centroids[blob], overlap, region)


def detect_all(rgb, camera, colour, top_height=CUBE, limit=8):
    """Every separate blob of ``colour``, largest first, each fitted as in :func:`detect`."""
    found, seen = [], np.zeros(rgb.shape[:2], bool)
    while len(found) < limit:
        one = detect(rgb, camera, colour, top_height, exclude=seen)
        if one is None:
            break
        found.append(one)
        seen |= cv2.dilate(one.region.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return found
