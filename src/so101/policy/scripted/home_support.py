"""Static support of equal-mass, upright wooden cubes. Distances in metres."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .home_vision import CUBE

# Allow for the rounded edge, then reserve space for placement and camera error.
FLAT = CUBE - 2 * .00065
MIN_MARGIN = .004
MIN_OVERLAP = .55


@dataclass(frozen=True)
class Support:
    level: int
    margin: float
    overlap: float

    @property
    def safe(self):
        return self.margin >= MIN_MARGIN and self.overlap >= MIN_OVERLAP


def supports(stack, xy, yaw):
    """Check every contact including the table after adding a proposed cube.

    The weight transmitted across an interface is that of all cubes above it.
    Its line of action must be inside BOTH flat faces at that interface.
    """
    centers = np.array([c.xy for c in stack] + [xy], float)
    angles = np.array([c.yaw for c in stack] + [yaw], float)
    if not (np.isfinite(centers).all() and np.isfinite(angles).all()):
        raise ValueError("Non-finite support geometry")
    faces = [cv.boxPoints((tuple(p * 1000), (FLAT * 1000,) * 2, float(np.degrees(a))))
             for p, a in zip(centers, angles)]
    result = []
    for i, face in enumerate(faces):
        com = tuple(centers[i:].mean(axis=0) * 1000)
        lower = faces[max(0, i - 1)]
        area = cv.intersectConvexConvex(lower, face)[0] if i else (FLAT * 1000)**2
        margin = min(cv.pointPolygonTest(f, com, True) for f in (face, lower))
        result.append(Support(i + 1, margin / 1000, area / (FLAT * 1000)**2))
    return result
