"""Camera measurements for Home Wall: read a wall of piles, follow its copy, find loose and fallen cubes.

Both views are explained by drawing: a guess of the cubes is painted with the calibrated camera and compared
with the colours in the image. Only images, joint readings and calibration are used, never simulator poses.
"""
from itertools import product

import cv2 as cv
import numpy as np
from scipy.optimize import minimize

from .home_vision import CUBE, HUES, REFERENCE, TABLE, Phone, Seen, Wrist, colour_mask, corners

COLOURS = tuple(HUES)
MOST_COLUMNS, MOST_LEVELS, MOST_CUBES = 4, 4, 8
SCALE = 3                # sub-pixel drawing
CLEAR = .80              # share of a cube's visible outline that must have its colour
GAIN = .025              # least improvement, in cube areas, from assuming a cube on top
LEAST_PIXELS = 220


def label_image(rgb):
    hsv, out = cv.cvtColor(rgb, cv.COLOR_RGB2HSV), np.zeros(rgb.shape[:2], np.uint8)
    for i, colour in enumerate(COLOURS, 1):
        out[colour_mask(hsv, colour)] = i
    return out


class WallWrist(Wrist):
    """Reads the reference wall. Columns run chair-left to chair-right, bottom first."""

    def _hull(self, x, y, level, joints):
        points = self.project(corners((x, y), 0.0, level), joints)
        return None if (points < 0).any() else np.round(cv.convexHull(points.astype(np.float32))).astype(np.int32)

    def read_wall(self, image, joints):
        labels = label_image(image)
        seen = labels > 0
        # Keep only the colours around the reference: loose cubes can be in view too.
        zone = np.zeros_like(labels)
        box = [[REFERENCE[0] + dx, REFERENCE[1] + dy, z] for dx in (-.03, .03) for dy in (-.072, .072)
               for z in (0, MOST_LEVELS * CUBE + .01)]
        uv = self.project(box, joints)
        if (uv < 0).any():
            return {"columns": [], "uncertain": True}
        cv.fillConvexPoly(zone, np.round(cv.convexHull(uv.astype(np.float32))).astype(np.int32), 1)
        seen = seen & (zone > 0)
        best = []
        for n in range(1, MOST_COLUMNS + 1):
            for dx, dy in product((-.002, 0, .002), repeat=2):
                masks = []
                for i in range(n):
                    y, pile = REFERENCE[1] + dy + ((n - 1) / 2 - i) * CUBE, []
                    mask = np.zeros_like(labels)
                    for z in range(MOST_LEVELS):
                        hull = self._hull(REFERENCE[0] + dx, y, z, joints)
                        if hull is None:
                            break
                        cv.fillConvexPoly(mask, hull, 1)
                        pile.append(mask.astype(bool))
                    masks.append(pile)
                for heights in product(range(1, MOST_LEVELS + 1), repeat=n):
                    if sum(heights) > MOST_CUBES or any(len(p) < h for p, h in zip(masks, heights)):
                        continue
                    guess = np.logical_or.reduce([p[h - 1] for p, h in zip(masks, heights)])
                    best.append((np.count_nonzero(guess & seen) / max(np.count_nonzero(guess | seen), 1),
                                 n, heights, dx, dy))
        if not best:
            return {"columns": [], "uncertain": True}
        best.sort(key=lambda b: -b[0])
        score, n, heights, dx, dy = best[0]
        rival = next((b[0] for b in best if b[1:3] != (n, heights)), 0)
        columns, sure = [], score > .88 and score - rival > .008
        for i, h in enumerate(heights):
            pile = []
            for z in range(h):
                spots = [[REFERENCE[0] + dx - CUBE / 2, REFERENCE[1] + dy + ((n - 1) / 2 - i) * CUBE + a, (z + b) * CUBE]
                         for a in (-.009, -.003, .003, .009) for b in (.25, .5, .75)]
                found = [labels[v, u] for u, v in np.round(self.project(spots, joints)).astype(int)
                         if 0 <= u < 640 and 0 <= v < 480]
                votes = np.bincount([f for f in found if f], minlength=5)
                if votes.sum() < 4 or votes.max() < .8 * votes.sum():
                    sure = False
                pile.append(COLOURS[max(int(votes.argmax()) - 1, 0)])
            columns.append(pile)
        return {"columns": columns, "uncertain": not sure, "score": round(score, 3), "margin": round(score - rival, 3)}


class WallPhone(Phone):
    """Follows the copy and finds every other cube in the overhead view."""

    def _paint(self, canvas, cube, level, lo):
        cv.fillConvexPoly(canvas, self._hull(cube.xy, cube.yaw, level, lo - .5, SCALE), COLOURS.index(cube.colour) + 1)

    def _crop(self, labels, xy, level, half):
        middle = self.project([[*xy, (level + .5) * CUBE]])[0]
        lo = np.maximum(np.round(middle).astype(int) - half, 0)
        crop = labels[lo[1]:lo[1] + 2 * half, lo[0]:lo[0] + 2 * half]
        return lo, cv.resize(crop, None, fx=SCALE, fy=SCALE, interpolation=cv.INTER_NEAREST)

    def fit(self, labels, colour, level, start, others=(), yaw=0.0, half=34):
        """Fit one cube. ``others``: (Seen, level) of the cubes around it. Returns Seen and its gain over no cube."""
        lo, truth = self._crop(labels, start, level, half)
        below, above = np.zeros_like(truth), np.zeros_like(truth)
        for other, z in sorted(others, key=lambda o: o[1]):
            self._paint(below if z <= level else above, other, z, lo)
        code = COLOURS.index(colour) + 1

        def picture(v):
            image, own = below.copy(), np.zeros_like(truth)
            cv.fillConvexPoly(own, self._hull(v[:2] / 1000, v[2] / 50, level, lo - .5, SCALE), 1)
            own = (own > 0) & (above == 0)
            image[own] = code
            image[above > 0] = above[above > 0]
            return image, own

        def loss(v):
            image, _ = picture(v)
            return -np.count_nonzero((image == truth) & (image > 0)) / max(np.count_nonzero(image | truth), 1)

        best = None
        for turn in (yaw, yaw + np.pi / 8, yaw - np.pi / 8, yaw + np.pi / 4):
            v = np.r_[1000 * np.asarray(start), 50 * turn]
            simplex = v + np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 5.]])
            r = minimize(loss, v, method="Nelder-Mead", options=dict(initial_simplex=simplex, xatol=.05, fatol=1e-4, maxiter=90))
            if best is None or r.fun < best.fun - 1e-4:
                best = r
            if best.fun < -.95:
                break
        image, own = picture(best.x)
        area = max(np.count_nonzero(own), 1)
        share = np.count_nonzero(truth[own] == code) / area
        without = np.where(above > 0, above, below)
        gain = (np.count_nonzero((image == truth) & (image > 0)) - np.count_nonzero((without == truth) & (without > 0))
                + np.count_nonzero((without > 0) & (without != truth)) - np.count_nonzero((image > 0) & (image != truth))) / area
        turn = (best.x[2] / 50 + np.pi / 4) % (np.pi / 2) - np.pi / 4
        return Seen(colour, best.x[:2] / 1000, turn, share), gain

    def follow(self, labels, piles, slots=None):
        """Measure the top of every pile again and drop cubes that are gone. ``piles``: lists of Seen, bottom first.
        A cube on the table farther than half a cube from its slot no longer counts as standing in the wall."""
        piles = [list(p) for p in piles]
        for _ in range(2):
            for i, pile in enumerate(piles):
                while pile:
                    z = len(pile) - 1
                    old = pile[z]
                    others = [(c, k) for p in piles for k, c in enumerate(p) if c is not old]
                    new, gain = self.fit(labels, old.colour, z, old.xy, others, old.yaw)
                    under = pile[z - 1].xy if z else old.xy if slots is None else slots[i]
                    if new.overlap >= CLEAR and gain >= GAIN and np.linalg.norm(new.xy - under) < .55 * CUBE:
                        pile[z] = new
                        break
                    pile.pop()
        return piles

    def scattered(self, labels, piles):
        """Every cube on the table that is not part of the copy, however close to it."""
        wall = [(c, z) for p in piles for z, c in enumerate(p)]
        explained = np.zeros_like(labels)
        for cube, z in sorted(wall, key=lambda o: o[1]):
            hull = np.round(cv.convexHull(self.project(corners(cube.xy, cube.yaw, z)).astype(np.float32))).astype(np.int32)
            cv.fillConvexPoly(explained, hull, 1)
        explained = cv.dilate(explained, np.ones((5, 5), np.uint8)) > 0
        found = []
        for code, colour in enumerate(COLOURS, 1):
            count, parts, stats, centres = cv.connectedComponentsWithStats(((labels == code) & ~explained).astype(np.uint8))
            for i in range(1, count):
                if stats[i, 4] < LEAST_PIXELS:
                    continue
                xy = self.on_plane(centres[i], .6 * CUBE)
                if not all(a <= v <= b for v, (a, b) in zip(xy, TABLE)):
                    continue
                cube, gain = self.fit(labels, colour, 0, xy, wall)
                if cube.overlap >= CLEAR and gain > .3:
                    found.append(cube)
        return found
