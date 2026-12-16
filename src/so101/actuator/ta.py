"""TA recording units at the simulator boundary. No device I/O."""

import numpy as np

DEGREES_PER_TICK = 360.0 / 4095


def joint_offsets_deg(arm, side):
    """Follower angle plus this offset gives the corresponding URDF angle."""
    cal = arm.get("ta", {}).get(side, {})
    return np.asarray(cal.get("joint_delta_deg", [0.0] * 5), dtype=float)


def root_offset_m(arm, side):
    """Fitted translation from the nominal base, in table coordinates."""
    cal = arm.get("ta", {}).get(side, {})
    return np.asarray(cal.get("root_delta_world_mm", [0.0] * 3), dtype=float) / 1000


def demo_degrees(values, arm, *, side="right"):
    """Convert normalized follower readings to degrees, keeping jaw travel in percent.

    Six columns describe one follower. Twelve columns are ordered left, right.
    For recorded actions this is the receiving follower's target interpretation,
    not a conversion to the demonstrator's physical joint angles.
    """
    x = np.asarray(values, dtype=float)
    if not x.ndim or x.shape[-1] not in (6, 12) or not np.isfinite(x).all():
        raise ValueError("Expected finite TA vectors of length 6 or 12")
    if side not in ("left", "right") or "ta" not in arm:
        raise ValueError("Use setup=ta and a named follower")
    out = x.copy()
    for i, name in enumerate(("left", "right") if x.shape[-1] == 12 else (side,)):
        spans = np.asarray(arm["ta"][name]["span_ticks"][:5], dtype=float)
        out[..., 6 * i : 6 * i + 5] *= spans * DEGREES_PER_TICK / 200
    return out


def jaw_range(arm, side, lower, upper):
    """Return angles at 0/100% and the reachable percentage interval.

    A calibration span can extend past a mechanical stop. Keep the URDF
    stops intact, and use the same affine map for reset, actuation and readout.
    """
    if "ta" not in arm:
        return lower, upper, (0.0, 100.0)
    cal = arm["ta"][side]
    span = np.deg2rad(cal["span_ticks"][5] * DEGREES_PER_TICK)
    floor = float(cal["lower_pct"])
    if not 0 <= floor < 100 or not span > 0 or not upper > lower:
        raise ValueError("Invalid jaw travel calibration")
    start = lower - floor * span / 100
    return (
        start,
        start + span,
        (floor, min(100.0, floor + (upper - lower) * 100 / span)),
    )
