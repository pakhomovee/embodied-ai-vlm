"""Shared capture and approach geometry for the 30 mm cubes."""

import numpy as np


def capture(local, error, opening, previous_opening):
    """Allow a seated cube to close even if one joint cannot reach its IK target."""
    if opening <= 20 or previous_opening <= 17.05:
        return False  # empty pinch, reopen before another attempt
    closing = previous_opening < 44
    x, y, z = local
    seated = 0.010 < x < 0.026 and abs(y) < 0.010 and -0.102 < z < -0.084
    # Keep correcting through closure. Require a much better fit to the IK
    # solution when the cube isn't centered between the fingers.
    return error < (7 if closing else 1.65) or seated and error < (13 if closing else 7)


def descent(q, previous, hover, low, local):
    """Project onto the descent segment and correct sideways drift each tick."""
    # If the target reached the bottom while the fixed finger was still on
    # top of the cube, unload it before attempting another descent.
    if (
        local[2] < -0.111
        and local[0] < 0.009
        and np.max(abs(q[:5] - low)) > 5
        and np.max(abs(previous[:5] - low)) < 3
    ):
        return None
    path = low - hover
    norm_sq = max(0.001, path @ path)
    f = np.clip((q[:5] - hover) @ path / norm_sq, 0, 1)
    off = np.max(abs(q[:5] - hover - f * path))
    if off >= 5 + 5 * f or q[5] <= 35 or previous[5] >= 50:
        return None
    progress = np.clip((previous[:5] - hover) @ path / norm_sq, 0, 1)
    advance = 1.8 / max(1.0, np.max(abs(path)))
    return hover + min(1.0, progress + advance) * path
