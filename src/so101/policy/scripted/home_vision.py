"""Camera measurements for Home Copy: read the reference in the wrist view, locate cubes in the phone view.

Only images, joint readings and the station calibration are used, never simulator poses.
World coordinates are metres from the middle of the clamped table edge.
"""
import json
from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.optimize import minimize

from ...simulator.home_copy import CONFIG, COPY, EDGE, MODEL, ROOT, phone_pose

CUBE = EDGE / 1000
SPOT = np.array(COPY) / 1000
REFERENCE = np.array(MODEL) / 1000
# OpenCV hue ranges (0-180), least saturation, least value.
HUES = {"red": ((168, 188), 120, 40), "yellow": ((16, 34), 130, 60),
        "green": ((45, 90), 75, 30), "blue": ((98, 128), 100, 30)}
CORNERS = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5) for z in (0, 1.)]) * CUBE
TABLE = ((0.10, 0.325), (-0.25, 0.25))   # where loose cubes are looked for
AWAY_M = 0.040      # cubes nearer the copy site than this belong to the copy
GOOD = 0.86         # outline overlap of a reliable measurement
GAIN = 0.02         # least improvement from assuming a cube on top


def colour_mask(hsv, colour, ranges=HUES):
    (low, high), saturation, value = ranges[colour]
    hue = hsv[..., 0].astype(int)
    inside = (hue >= low) & (hue <= high) | (hue + 180 >= low) & (hue + 180 <= high)
    return inside & (hsv[..., 1] >= saturation) & (hsv[..., 2] >= value)


@dataclass
class Seen:
    colour: str
    xy: np.ndarray
    yaw: float       # of the vertical faces, within +-45 degrees
    overlap: float


def corners(xy, yaw, level):
    c, s = np.cos(yaw), np.sin(yaw)
    return CORNERS @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.]]) + [*xy, level * CUBE]


class Phone:
    half_window, min_pixels, min_overlap = 42, 500, GOOD
    mask = staticmethod(colour_mask)

    def __init__(self):
        self.pose = phone_pose()
        self.k = np.array(CONFIG["phone_K"], float)

    def project(self, points):
        rays = (1000 * np.atleast_2d(points) - self.pose[:3, 3]) @ self.pose[:3, :3] @ self.k.T
        return rays[:, :2] / rays[:, 2:]

    def on_plane(self, uv, height):
        ray = self.pose[:3, :3] @ np.linalg.solve(self.k, np.r_[uv, 1.])
        return (self.pose[:3, 3] + ray * (1000 * height - self.pose[2, 3]) / ray[2])[:2] / 1000

    def _hull(self, xy, yaw, level, origin, scale=4):
        points = cv.convexHull(self.project(corners(xy, yaw, level)).astype(np.float32))
        return np.round((points - origin) * scale).astype(np.int32)

    def _fit(self, mask, start, level, under=()):
        """Fit one cube outline to ``mask``. ``under``: (xy, yaw, same colour?) of the cubes below it."""
        middle = self.project([[*start, (level + .5) * CUBE]])[0]
        half = self.half_window
        lo = np.maximum(np.round(middle).astype(int) - half, 0)
        crop = mask[lo[1]:lo[1] + 2 * half, lo[0]:lo[0] + 2 * half]
        truth = cv.resize(crop.astype(np.uint8), None, fx=4, fy=4, interpolation=cv.INTER_NEAREST)
        base = np.zeros_like(truth)
        for below, (xy, yaw, same) in enumerate(under):
            cv.fillConvexPoly(base, self._hull(xy, yaw, below, lo - .5), int(same))

        def loss(v):
            image = base.copy()
            cv.fillConvexPoly(image, self._hull(v[:2] / 1000, v[2] / 50, level, lo - .5), 1)
            return -np.count_nonzero(image & truth) / max(np.count_nonzero(image | truth), 1)

        best = None
        for yaw in (0, np.pi / 8, np.pi / 4, -np.pi / 8):
            v = np.r_[1000 * np.asarray(start), 50 * yaw]
            simplex = v + np.array([[0, 0, 0], [5, 0, 0], [0, 5, 0], [0, 0, 7.]])
            r = minimize(loss, v, method="Nelder-Mead",
                         options=dict(initial_simplex=simplex, xatol=.05, fatol=1e-4, maxiter=120))
            if best is None or r.fun < best.fun:
                best = r
            if best.fun < -.95:
                break
        # A cube of the same colour just below can pass for the top one: adding the top must explain more.
        without = np.count_nonzero(base & truth) / max(np.count_nonzero(base | truth), 1)
        if -best.fun < without + GAIN:
            best.fun = 0.0
        yaw = (best.x[2] / 50 + np.pi / 4) % (np.pi / 2) - np.pi / 4
        return best.x[:2] / 1000, yaw, -best.fun

    def reject(self, colour, reason):
        pass

    def loose_fit(self, mask, xy, colour):
        return self._fit(mask, xy, 0)

    def loose(self, image):
        """Every separate cube lying on the table outside the copy site."""
        hsv, found = cv.cvtColor(image, cv.COLOR_RGB2HSV), []
        for colour in HUES:
            mask = self.mask(hsv, colour)
            count, labels, stats, centres = cv.connectedComponentsWithStats(mask.astype(np.uint8))
            for i in range(1, count):
                area = stats[i, 4]
                if area < self.min_pixels:
                    if area >= self.min_pixels // 4:
                        self.reject(colour, f"small area={area} px")
                    continue
                xy = self.on_plane(centres[i], .6 * CUBE)
                if not all(a <= v <= b for v, (a, b) in zip(xy, TABLE)):
                    self.reject(colour, f"outside table xy_mm={np.round(xy*1000).tolist()} area={area}")
                    continue
                xy, yaw, overlap = self.loose_fit(labels == i, xy, colour)
                if overlap <= self.min_overlap or np.linalg.norm(xy - SPOT) <= AWAY_M:
                    why = "outline" if overlap <= self.min_overlap else "copy site"
                    self.reject(colour, f"{why} xy_mm={np.round(xy*1000).tolist()} area={area} fit={overlap:.3f}")
                else:
                    found.append(Seen(colour, xy, yaw, overlap))
        return found

    def on_copy(self, image, colour, level, under=()):
        """The cube of ``colour`` on top of ``level`` others at the copy site, or None.
        ``under``: the Seen cubes below, bottom first."""
        mask = self.mask(cv.cvtColor(image, cv.COLOR_RGB2HSV), colour)
        start = under[-1].xy if under else SPOT
        xy, yaw, overlap = self._fit(mask, start, level, [(c.xy, c.yaw, c.colour == colour) for c in under])
        if overlap < self.min_overlap or np.linalg.norm(xy - start) > .8 * CUBE:
            self.reject(colour, f"tower level={level+1} fit={overlap:.3f} shift_mm={1000*np.linalg.norm(xy-start):.1f}")
            return None
        return Seen(colour, xy, yaw, overlap)


class Wrist:
    ranges = HUES
    sample_y = (-.007, 0, .007)
    sample_z = (.3, .5, .7)

    def __init__(self, kin, mount=None):
        """``mount``: the calibrated camera pose in the gripper frame, in mm (default: the first calibration)."""
        if mount is None:
            mount = json.loads((ROOT / "configs/mt01_home_wrist.json").read_text())["gripper_from_opencv_camera_mm"]
        self.mount = np.array(mount, float)
        self.mount[:3, 3] /= 1000
        self.k, self.d = np.array(CONFIG["wrist_K"], float), np.array(CONFIG["wrist_D"], float)
        self.kin = kin
        self.to_gripper = np.linalg.inv(kin.chain[-1][2])   # the tool frame is fixed to gripper_link

    def project(self, points, joints):
        camera = self.kin._matrix(joints) @ self.to_gripper @ self.mount
        local = (np.atleast_2d(points) - camera[:3, 3]) @ camera[:3, :3]
        uv = cv.projectPoints(local.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.k, self.d)[0].reshape(-1, 2)
        uv[local[:, 2] <= .01] = -1
        return uv

    def read(self, image, joints):
        """Colours of the reference tower, bottom first, in the copy contract's format."""
        hsv = cv.cvtColor(image, cv.COLOR_RGB2HSV)
        tower, uncertain = [], False
        for level in range(6):   # the contract's tallest tower
            # The rear of a cube is hidden only by the cube itself, while the space above the last
            # cube's front edge shows its top face. So the rear tells whether there is a cube.
            rear = self._sample(hsv, joints, level, CUBE / 2, any_colour=True)
            if len(rear) < 6:   # out of view
                uncertain = True
                break
            empty = rear.count(None) / len(rear)
            if empty > .75:
                break
            front = self._sample(hsv, joints, level, -CUBE / 2)
            top = max(set(front), key=front.count) if front else None
            if top is None or empty > .25 or front.count(top) < .75 * len(front):
                uncertain = True
                break
            tower.append(top)
        return {"columns": [tower], "uncertain": bool(uncertain or not tower)}

    def _sample(self, hsv, joints, level, dx, any_colour=False):
        """Colours seen at nine points of one cube's front or rear face; None where there is no block colour."""
        spots = [[REFERENCE[0] + dx, REFERENCE[1] + dy, (level + dz) * CUBE]
                 for dy in self.sample_y for dz in self.sample_z]
        seen = []
        for u, v in np.round(self.project(spots, joints)).astype(int):
            if 2 <= u < 638 and 2 <= v < 478:
                patch = hsv[v - 2:v + 3, u - 2:u + 3]
                share = {c: colour_mask(patch, c, self.ranges).mean() for c in HUES}
                top = max(share, key=share.get)
                seen.append(top if (sum(share.values()) if any_colour else share[top]) > .6 else None)
        return seen
