"""Plan a synchronized approach to the course Lift reference. No device I/O."""

import numpy as np

from scripts.follower_ranges import normalized
from scripts.home_motor_check import require
from scripts.lift_episode import check_workspace
from scripts.lift_home import (
    PROFILE,
    classify,
    course_target_ticks,
    geometry,
    near_limit,
    outside_limits,
    require_course_reset,
    validate,
)


def reset_path(start, *, shoulder_first=False):
    """Keep the original hold if already home. Stop at the first strict Reset sample."""
    validate()
    start = np.asarray(start)
    if start.shape != (6,) or not np.issubdtype(start.dtype, np.integer):
        raise ValueError("Expected six integer encoder readings")
    problem = outside_limits(start) or near_limit(start)
    if problem:
        raise RuntimeError(problem)
    q = normalized(PROFILE, start)
    check_workspace(q)
    reset, broad = classify(q)
    require(broad.all(), "Outside the course Lift starting region")
    if reset.all():
        return start[None, :].copy()

    # Both approaches aim at exactly the same calibrated reference. This
    # local path never requests the stock Reset's 50% gripper opening.
    goal = course_target_ticks()
    targets = [goal]
    if shoulder_first:
        waypoint = start.copy()
        waypoint[1] = goal[1]
        targets.insert(0, waypoint)
    path = [start]
    for stop in targets:
        count = int(abs(stop - path[-1]).max())
        for ticks in np.rint(np.linspace(path[-1], stop, count + 1)[1:]).astype(int):
            state = normalized(PROFILE, ticks)
            check_workspace(state)
            path.append(ticks)
            if classify(state)[0].all():
                require_course_reset(ticks)
                return np.stack(path)
    require_course_reset(path[-1])
    return np.stack(path)


def check_path(start, report=None):
    """Reject possible jaw contact before making any motor write."""
    checks = {}
    for name in ("direct", "shoulder_first"):
        path = reset_path(start, shoulder_first=name == "shoulder_first")
        estimates = geometry([normalized(PROFILE, ticks) for ticks in path])
        checks[name] = estimates
        if report is not None:
            report["reset_clearance_mm"] = checks
        if all(item["min_mm"] > 0 for item in estimates.values()):
            if report is not None:
                report["reset_path"] = "already_home" if len(path) == 1 else name
            return path
        if len(path) == 1:
            break
    raise RuntimeError(f"Possible table contact during course Reset. Jaw heights in mm {checks}")
