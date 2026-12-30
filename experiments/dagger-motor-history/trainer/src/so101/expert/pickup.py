"""Shared capture and approach geometry for the 30 mm cubes."""

import os

import numpy as np


# Pin this for the entire collection process, including replay workers.
ROBUST = os.environ.get("SO101_ROBUST_EXPERT", "1") == "1"


def refined_setup(env):
    return (getattr(env, "domain", {}).get("setup") == "ta_refined"
            or env.config.setup.get("profile") == "ta_refined")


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


def descent(q, previous, hover, low, local, *, refined=False):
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
    # A model can lag on roll while the pads are already over the cube.
    # Only widen the path near the pinch axis, never over a blocked finger.
    aligned = refined and ROBUST and .004 < local[0] < .036 and abs(local[1]) < .019
    if off >= 5 + 5 * f + (3 if aligned else 0) or q[5] <= (30 if aligned else 35) or previous[5] >= 50:
        return None
    progress = np.clip((previous[:5] - hover) @ path / norm_sq, 0, 1)
    advance = 1.8 / max(1.0, np.max(abs(path)))
    return hover + min(1.0, progress + advance) * path


def grip_ready(local, opening, previous_opening, *, refined=False):
    """Start closing on finger overlap, independent of the IK joint residual.

    Local X is the pinch axis. The cube is 30 mm wide. During closure use
    a wider envelope so slight slip doesn't immediately reverse the fingers.
    A nearly shut, empty pinch needs to reopen before the next attempt.
    """
    x, y, z = local
    closing = previous_opening < 44
    if opening < 14 or (not closing and opening < 27):
        return False
    margin = (.003 if closing else 0.) + (.0015 if refined else 0.)
    if refined and ROBUST:
        # A shallow bite needs lateral overlap. Once the cube is deeper
        # between the fingers, allow more centering error during closure.
        if -.107 < z < -.078:
            margin += .0025
        elif .009 < x < .031 and abs(y) < .012:
            margin += .0015
    return (.006 - margin < x < .034 + margin and abs(y) < .015 + margin
            and -.109 - margin < z < -.076 + margin)
