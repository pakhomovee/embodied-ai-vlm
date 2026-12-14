"""Simulation-only demonstration generator. Never used by a deployed policy."""
from math import atan2

import numpy as np

from .supervision import wrist_chain, wrist_pose

CAP_CONTROLLER = "cap_ik_v2"


def _vertical_grip(layout, chain, xy, z, yaw):
    """Solve the five arm joints for a downward approach and a horizontal pinch."""
    def residual(q):
        p, r = wrist_pose(layout, chain, q)
        # Wrist pitch moves in the shoulder's radial plane. Local X closes the jaws.
        pan = np.deg2rad(q[0])
        pitch_error = r[0, 2] * np.cos(pan) - r[1, 2] * np.sin(pan)
        roll_error = r[1, 0] * np.cos(yaw) - r[0, 0] * np.sin(yaw)
        return np.r_[p - [*xy, z], pitch_error, roll_error]

    q = np.array([0., -29., 58., 61., np.rad2deg(yaw) + 2.79])
    for _ in range(12):
        error = residual(q)
        if np.max(abs(error)) < 1e-6:
            return q
        jacobian = np.column_stack([(residual(q + delta) - error) / .001 for delta in np.eye(5) * .001])
        q -= np.linalg.lstsq(jacobian, error, rcond=None)[0]
    return None


def cap_actions(env, targets):
    """Plan once from the settled cap pose, then issue only bounded joint commands."""
    if env.config.get("lift_object", {}).get("name") != "shampoo_cap" or env.steps:
        raise ValueError("Cap expert requires a freshly reset shampoo-cap scene")
    drive = env.drives["right"]
    targets.validate_drive(drive)
    previous = drive.read()
    pose = env.cubes["red"].pose
    axis = pose.to_transformation_matrix()[:2, 1]  # short axis
    if axis[0] < 0:
        axis = -axis
    yaw = atan2(axis[1], axis[0])
    # The inner edge of the fixed pad is at X = -7.9 mm in the link frame.
    # Leave 1.9 mm of approach space before the moving jaw closes.
    if not env.config.lift_object.split_fixed_jaw:
        raise ValueError("The cap teacher requires the split fixed-jaw geometry")
    xy = pose.p[:2] - axis * (env.config.lift_object.size_mm[1] / 2000 - .006)
    setup = env.config.setup
    chain = wrist_chain(setup.arm, camera=False)
    low, high = [_vertical_grip(setup.layout, chain, xy, z, yaw) for z in (.109, .183)]
    if low is None or high is None:
        return
    # Approach open, descend, close, then preserve the commanded grip throughout ascent and hold.
    for goal, ticks, dwell in ((np.r_[high, 50], 35, 6), (np.r_[low, 50], 25, 9),
                               (np.r_[low, 17], 13, 6), (np.r_[high, 17], 30, env.config.max_steps)):
        start = previous
        ticks = max(ticks, int(np.ceil(max(abs(goal - start) / targets.slew))))
        for i in range(1, ticks + dwell + 1):
            requested = start + (goal - start) * min(1., i / ticks)
            previous = targets.demonstration(requested, previous)
            yield previous
            if env.done:
                return
