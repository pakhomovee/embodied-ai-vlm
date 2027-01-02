"""Analytic SO-101 top-down IK. Distances in mm, central bearing in radians."""

from math import acos, asin, atan2, cos, degrees, hypot, pi, radians, sin

import numpy as np

TAU = 2 * pi
L1, L2 = hypot(112.57, 28), hypot(134.9, 5.2)
A, B = atan2(112.57, 28), atan2(5.2, 134.9)
TWIST = atan2(0.0486603, 0.998815387)
BASE = np.array([61.20015, 0.0, 119.00026])
HOME_ZERO = np.array([9.26, -1.34, -6.56, -0.74, 3.0])
CAP = np.array([3.0, 4.0, 4.0, 3.0, 3.0])
LIMITS = np.array([[-110.0, 110.0], [-100.0, 100.0], [-97.0, 97.0], [-95.0, 95.0], [-158.0, 163.0]])


def wrap(x):
    return (x + pi) % TAU - pi


def face_angle(rot):
    axis = (int(abs(rot[2]).argmax()) + 1) % 3
    return atan2(rot[1, axis], rot[0, axis])


def ik(base, center, yaw, depth=16.0, side=0.0, dz=0.0, tilt=0.0):
    """Target offset (-depth, side, dz) in gripper_frame_link; yaw of minus tool X.
    Tilt is outward from vertical. Return unconstrained follower degrees and reach slack.
    """
    x, y, z = center - base
    dx = depth - 7.9
    dy = side - 0.218121
    l = 159.2274 + dz
    ca, sa = cos(tilt), sin(tilt)
    cx = x - dx * cos(yaw) + dy * sin(yaw)
    cy = y - dx * sin(yaw) - dy * cos(yaw)
    pan = -atan2(cy, cx) - asin(min(1.0, 0.1778 / max(hypot(cx, cy), 0.18)))
    beta = wrap(yaw + pan)
    d = dx * cos(beta) - dy * sin(beta)
    X = x * cos(pan) - y * sin(pan) - 30.3992 - l * sa - d * ca
    Z = z + l * ca - d * sa
    r = hypot(X, Z)
    angle = acos(min(1.0, max(-1.0, (r * r - L1 * L1 - L2 * L2) / (2 * L1 * L2))))
    upper = atan2(Z, X) + atan2(L2 * sin(angle), L1 + L2 * cos(angle))
    q1 = A - upper
    q2 = angle - A + B
    q3 = pi / 2 - tilt - q1 - q2
    q4 = wrap(beta + TWIST)
    return np.array(
        [degrees(pan), degrees(q1), degrees(q2), degrees(q3), degrees(q4)]
    ) - HOME_ZERO, L1 + L2 - r


def solve(base, target, yaw, depth=16.0, side=0.0, dz=0.0, max_wrist=93.0):
    # Outward tilt buys reach and wrist-flex margin on the far edge.
    tilt = 0.0
    for _ in range(5):
        q, slack = ik(base, target, yaw, depth, side, dz, tilt)
        if slack >= 0.4 and q[3] <= max_wrist + 0.15:
            break
        tilt += radians(min(6.0, max(0.4, (0.75 - slack) / 2.6, (q[3] - max_wrist) * 0.65)))
    return q, tilt, slack


def valid_pair(a, b, yaw1, yaw2, gap=5.0):
    # Separating-axis clearance for two enclosing squares.
    x, y = b[0] - a[0], b[1] - a[1]
    c, s = cos(yaw1 - yaw2), sin(yaw1 - yaw2)
    sep = 14.5 * (1 + abs(c) + abs(s)) + gap
    return any(
        max(abs(x * cos(u) + y * sin(u)), abs(y * cos(u) - x * sin(u))) >= sep for u in (yaw1, yaw2)
    )


def fk(base, q):
    """World pose in mm of gripper_frame_link, from 5 physical follower degrees."""
    pan, lift, elbow, flex, roll = np.radians(q[:5] + HOME_ZERO)
    theta = pi / 2 - lift - elbow - flex
    along = np.array([cos(pan), -sin(pan), 0.0])
    lateral = np.array([sin(pan), cos(pan), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    d = along * cos(theta) + up * sin(theta)
    down = along * sin(theta) - up * cos(theta)
    beta = roll - TWIST
    x = -d * cos(beta) - lateral * sin(beta)
    y = -d * sin(beta) + lateral * cos(beta)
    a = A - lift
    b = B - lift - elbow
    m = np.eye(4)
    m[:3, :3] = np.column_stack([x, y, down])
    m[:3, 3] = (
        base
        + along * (30.3992 + L1 * cos(a) + L2 * cos(b))
        + up * (L1 * sin(a) + L2 * sin(b))
        - 0.1778 * lateral
        + 159.2274 * down
        + 7.9 * x
        - 0.218121 * y
    )
    return m
