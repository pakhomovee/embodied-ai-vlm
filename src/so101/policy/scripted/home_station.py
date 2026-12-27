"""Registration and perception for a Home Copy station. Inputs are RGB."""
import cv2 as cv
import numpy as np
from scipy.optimize import least_squares

from ...simulator.home_copy import CONFIG, phone_pose

from .home_vision import AWAY_M, CUBE, HUES, SPOT, Phone, Wrist, colour_mask, corners

# Home recordings have low-saturation green and dark blue faces under the shelf.
# Keep hue selective. Geometry and the known block size reject background patches.
HOME_HUES = {**HUES, "green": ((42, 90), 45, 25), "blue": ((98, 132), 50, 22)}


def rgb_view(image, sizes):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3:
        return None
    if image.shape[2] != 3 or image.shape[1::-1] not in sizes:
        return None
    return image if image.shape[1::-1] == sizes[0] else cv.resize(image, sizes[0])


def find_marks(rgb, expected, previous=None):
    """Locate five neutral black squares near the station's saved pixels, including the midpoint."""
    grey = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
    mask = cv.adaptiveThreshold(grey, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY_INV, 71, 32)
    # A dark cube beside a square can join the two contours in greyscale.
    mask[cv.cvtColor(rgb, cv.COLOR_RGB2HSV)[:, :, 1] > 105] = 0
    points = []
    for contour in cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        (u, v), (w, h), _ = cv.minAreaRect(contour)
        if min(w, h) < 10 or max(w, h) > 68 or not .72 < w / h < 1.4:
            continue
        if cv.contourArea(contour) < .76 * w * h:
            continue
        colour = rgb[round(v), round(u)]
        if colour.max() < 130 and np.ptp(colour) < 45:
            points.append((u, v))
    if len(points) < len(expected) - 1:
        return None
    distances = np.linalg.norm(np.asarray(points) - expected[:, None], axis=-1)
    ids = distances.argmin(axis=1)
    good = distances.min(axis=1) <= 36
    if len(set(ids[good])) != good.sum():
        return None
    matched = np.asarray(points)[ids]
    if good.all():
        return matched
    # One mark can be obscured by a cube. Require a prior five-mark lock and
    # four stable independent matches. Never extrapolate a camera move.
    if (previous is not None and good.sum() == 4
            and np.linalg.norm(matched[good] - previous[good], axis=1).max() < 1.5):
        return previous
    return None


class StationPhone(Phone):
    min_overlap = .80

    def __init__(self, layout=CONFIG):
        # Two names are used by the simulator calibration and the console layout.json.
        self.marks = np.asarray(layout.get("marks_uv", layout.get("mark_centers_uv")), float)
        self.xy = np.asarray(layout.get("marks_xy_mm", layout.get("mark_centers_xy")), float)
        self.k = np.asarray(layout["phone_K"], float)
        if (tuple(layout.get("size_px", (1280, 720))) != (1280, 720)
                or self.marks.shape != (5, 2) or self.xy.shape != (5, 2)
                or not np.allclose(self.xy, CONFIG["marks_xy_mm"], atol=.1)
                or self.k.shape != (3, 3) or not np.isfinite(self.k).all()
                or not np.isfinite(self.marks).all() or min(self.k[0, 0], self.k[1, 1]) <= 0):
            raise ValueError("Expected the five Home Copy marks and a 1280x720 phone calibration")
        self.pose = self._fit_marks(self.marks)
        self.report = None
        self.pending = []
        self.last_marks = None
        self._scale_window()

    def _fit_marks(self, pixels):
        pose = phone_pose(dict(marks_xy_mm=self.xy, marks_uv=pixels, phone_K=self.k))
        rays = (np.c_[self.xy, np.zeros(5)] - pose[:3, 3]) @ pose[:3, :3] @ self.k.T
        error = np.linalg.norm(rays[:, :2] / rays[:, 2:] - pixels, axis=1)
        if not (350 < pose[2, 3] < 1100 and (rays[:, 2] > 0).all() and error.max() < 4):
            raise ValueError("Inconsistent phone calibration")
        return pose

    def _scale_window(self):
        a, b = self.project([[*SPOT, 0], [SPOT[0] + CUBE, SPOT[1], 0]])
        size = np.linalg.norm(a - b)
        if not 21 <= size <= 60:
            raise ValueError("Phone resolution or zoom outside the supported range")
        self.half_window = round(1.12 * size)
        self.min_pixels = round(.34 * size**2)

    def registered_view(self, image):
        """Accept a full image or the console's full-frame resize. Recheck registration before planning."""
        rgb = rgb_view(image, ((1280, 720), (640, 480)))
        if rgb is None:
            return None
        marks = find_marks(rgb, self.marks, self.last_marks)
        if marks is None:
            return None
        try:
            self.pose = self._fit_marks(marks)
            self._scale_window()
        except (ValueError, cv.error):
            return None
        self.last_marks = marks
        # Match the task mask even for a raw camera stream. Only the wrist can read the reference.
        corners = [[x, y, z] for x in (.343, .401) for y in (-.08, .08) for z in (0, .235)]
        projected = self.project(corners)
        lo, hi = np.floor(projected.min(0)).astype(int), np.ceil(projected.max(0)).astype(int)
        return cv.rectangle(rgb.copy(), lo, hi, (0, 0, 0), -1)

    def reject(self, colour, reason):
        if self.report:
            self.report(f"rejected {colour}: {reason}")

    def loose(self, image):
        self.previous, self.pending = self.pending, []
        return super().loose(image)

    def loose_fit(self, mask, xy, colour):
        original = super().loose_fit(mask, xy, colour)
        pos, yaw, score = original
        if not .72 <= score <= self.min_overlap or np.linalg.norm(pos - SPOT) <= AWAY_M:
            return original
        # A faded edge can cost one pixel all around a 26 px face. Refit
        # this component alone, never connect it to neighbouring blobs.
        grown = cv.dilate(mask.astype('uint8'), cv.getStructuringElement(cv.MORPH_CROSS, (3, 3)))
        fit = self._fit(grown.astype(bool), xy, 0)
        center, angle, overlap = fit
        if (overlap <= self.min_overlap or np.linalg.norm(center - pos) > .002
                or abs(np.sin(2 * (angle - yaw))) > .35):
            return original
        self.pending.append((colour, center, angle))
        # Confirm in a separate registered survey before offering a grasp.
        for key, prev, heading in self.previous:
            if (key == colour and np.linalg.norm(prev - center) < .002
                    and abs(np.sin(2 * (angle - heading))) < .25):
                if self.report:
                    self.report(f"confirmed {colour} after edge refit {score:.3f} -> {overlap:.3f}")
                return fit
        self.reject(colour, f"awaiting repeat fit={score:.3f} expanded={overlap:.3f}")
        return original

    @staticmethod
    def mask(hsv, colour):
        mask = colour_mask(hsv, colour, HOME_HUES).astype(np.uint8)
        return cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)


class StationWrist(Wrist):
    ranges = HOME_HUES
    # Stay inside a 29 mm face with a few mm of camera or joint registration error.
    sample_y = (-.005, 0, .005)
    sample_z = (.40, .50, .60)

    def held_center(self, image, joints, colour, expected):
        """Estimate world XYZ from the local coloured silhouette and calibrated wrist.

        Constrain the cube to be upright and aligned with the measured jaw axis.
        A tilt about that axis changes the projection through the camera pose.
        """
        # Dark faces between the pads need a lower value threshold than
        # the reference scan. Keep these ranges local to the held object.
        ranges = {**self.ranges, "blue": ((95, 144), 92, 10), "green": ((40, 99), 46, 7)}
        mask = colour_mask(cv.cvtColor(image, cv.COLOR_RGB2HSV), colour, ranges)
        mask = cv.morphologyEx(mask.astype(np.uint8), cv.MORPH_OPEN, np.ones((3, 3), np.uint8))
        uv = self.project(expected, joints)[0]
        if not (0 <= uv[0] < image.shape[1] and 0 <= uv[1] < image.shape[0]):
            return None
        contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
        contour = next((c for c in contours if cv.pointPolygonTest(c, tuple(uv), False) > 0), None)
        if contour is None or cv.contourArea(contour) < 1800 or np.any(contour < 3) or np.any(
                contour >= np.array(image.shape[1::-1]) - 3):
            return None
        # A cube projects to a convex polygon. The outline of two touching
        # same-colour blocks can fit the extreme points yet have a deep notch.
        if cv.contourArea(contour) < .96 * cv.contourArea(cv.convexHull(contour)):
            return None
        jaw = self.kin._matrix(joints)[:2, 0]
        block = corners(np.zeros(2), np.arctan2(jaw[1], jaw[0]), 0) - [0, 0, CUBE / 2]
        theta = np.arange(48) * (2 * np.pi / 48)
        axes = np.stack([np.cos(theta), np.sin(theta)])
        observed = (contour[:, 0] @ axes).max(axis=0) + .5

        def residual(mm):
            pixels = self.project(expected + block + mm / 1000, joints)
            return (pixels @ axes).max(axis=0) - observed

        fit = least_squares(residual, np.zeros(3), loss="soft_l1", f_scale=2.,
                            max_nfev=18, ftol=1e-4)
        errors = np.abs(fit.fun)
        if (not fit.success or np.median(errors) > 3 or np.percentile(errors, 90) > 8
                or np.linalg.norm(fit.x) > .5 * CUBE * 1000):
            return None
        return expected + fit.x / 1000
