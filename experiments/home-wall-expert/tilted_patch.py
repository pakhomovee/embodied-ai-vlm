"""Vectorized search over free patches and wrist attitudes for a retained high grip."""

import numpy as np

from angled import Pose, grip_cloud
from clearance import part_margin
from geometry import HOME_ZERO, L1, L2, TWIST, A, B, fk
from motion import rel
from residual import sag


def wrap_many(angle):
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def batch_ik(base, points, yaw, off, pitch):
    """Solve geometry.ik for an array of world points and wrist angles."""
    x, y, z = (points - np.asarray(base)).T
    dx = -off[0] - 7.9
    dy = off[1] - 0.218121
    length = 159.2274 + off[2]
    ca, sa = np.cos(pitch), np.sin(pitch)
    cx = x - dx * np.cos(yaw) + dy * np.sin(yaw)
    cy = y - dx * np.sin(yaw) - dy * np.cos(yaw)
    pan = -np.arctan2(cy, cx) - np.arcsin(0.1778 / np.maximum(np.hypot(cx, cy), 0.18))
    beta = yaw + pan
    d = dx * np.cos(beta) - dy * np.sin(beta)
    along = x * np.cos(pan) - y * np.sin(pan) - 30.3992 - length * sa - d * ca
    vertical = z + length * ca - d * sa
    radius = np.hypot(along, vertical)
    angle = np.arccos(np.clip((radius * radius - L1 * L1 - L2 * L2) / (2 * L1 * L2), -1.0, 1.0))
    lift = A - np.arctan2(vertical, along) - np.arctan2(L2 * np.sin(angle), L1 + L2 * np.cos(angle))
    elbow = angle - A + B
    flex = np.pi / 2 - pitch - lift - elbow
    return np.degrees(
        np.column_stack((pan, lift, elbow, flex, wrap_many(beta + TWIST)))
    ) - HOME_ZERO, L1 + L2 - radius


def _poses():
    a, r = np.meshgrid(np.radians(np.arange(-68.0, 69.0, 4.0)), np.arange(245.0, 294.0, 6.0))
    grid = np.column_stack((np.cos(a.ravel()), np.sin(a.ravel()))) * r.ravel()[:, None]
    theta, b = np.meshgrid(
        np.radians(np.arange(30.0, 82.0, 4.0)), np.radians(np.arange(-140.0, 141.0, 10.0))
    )
    t, b = theta.ravel(), b.ravel()
    normals = np.stack((-np.sin(t) * np.cos(b), -np.sin(t) * np.sin(b), -np.cos(t)), axis=1)
    for x in (grid, t, b, normals):
        x.flags.writeable = False
    return grid, t, b, normals


# Pure geometry, independent of episode, past observations and actions.
PATCHES, PITCH, ROLL, NORMALS = _poses()


def has_clearance(v, points, centers, rotations, margin):
    # The cubes’ circumscribed radius and the gripper box filter distant
    # bodies. The remaining pairs are checked along the real cube axes.
    lo = points.min(0) - margin - 25.12
    hi = points.max(0) + margin + 25.12
    active = np.all((centers >= lo) & (centers <= hi), axis=1)
    if not np.any(active):
        return True
    return part_margin(points, v.hull_starts, centers[active], rotations[active]) >= margin


def solution(v, i):
    e = v.e
    d = v.params.dynamics
    off = rel(v, i)
    rotation = e.hand[:3, :3].T @ e.rot[i]
    hull = grip_cloud(v)
    xy = PATCHES + d.base[:2]
    mask = e.pos[:, 2] > 0.0
    mask[i] = False
    others = e.pos[mask]
    rotations = e.rot[mask]
    near = np.linalg.norm(xy[:, None] - others[None, :, :2], axis=2).min(1)
    wall = np.linalg.norm(xy[:, None] - v.params.sites()[None, :, :2], axis=2).min(1)
    valid = (
        (xy[:, 0] > 118)
        & (xy[:, 0] < 293)
        & (abs(xy[:, 1]) < 224)
        & (abs(xy[:, 1]) > 93)
        & (near > 62)
        & (wall > 92)
    )
    cost = np.linalg.norm(xy - e.pos[i, :2], axis=1) - 0.35 * near
    free = np.flatnonzero(valid)
    if not len(free):
        return
    free = free[np.argsort(cost[free], kind="stable")[:24]]
    dz = 14.5 * np.abs(NORMALS @ rotation).sum(1)
    floor = dz - NORMALS @ off + np.min(NORMALS @ hull.T, axis=1)
    turns = np.flatnonzero(floor > 0.60)
    if not len(turns):
        return
    angle_cost = 0.27 * np.abs(np.degrees(ROLL) - v.q[4]) + 0.54 * np.degrees(PITCH) - 0.5 * floor
    turns = turns[np.argsort(angle_cost[turns], kind="stable")[:95]]
    sample = np.repeat(free, len(turns))
    r = np.tile(turns, len(free))
    alpha = np.arctan2(PATCHES[sample, 1], PATCHES[sample, 0])
    yaw = wrap_many(alpha + ROLL[r])
    goals = np.column_stack((xy[sample], dz[r] + 1.6))
    joints, reach = batch_ik(d.base, goals, yaw, off, PITCH[r])
    comp = sag(v.gravity) - d.bias
    accepted = (
        (reach >= 1.0)
        & (joints[:, 2] <= 56.0)
        & np.all((joints + comp >= v.lower + 0.25) & (joints + comp <= v.upper - 0.25), axis=1)
    )
    indices = np.flatnonzero(accepted)
    if not len(indices):
        return
    above = goals[indices].copy()
    above[:, 2] = 84.0
    qa, ra = batch_ik(d.base, above, yaw[indices], off, np.minimum(0.70, PITCH[r[indices]]))
    enabled = (ra > 0.25) & np.all((qa + comp > v.lower + 0.1) & (qa + comp < v.upper - 0.1), axis=1)
    order = np.flatnonzero(enabled)
    if not len(order):
        return
    score = (
        cost[sample]
        + 1.1 * np.maximum(0.0, 101.0 - near[sample])
        + 0.28 * abs(joints[:, 4] - v.q[4])
        + 0.52 * np.degrees(PITCH[r])
        - 0.62 * np.minimum(10.0, floor[r])
    )
    order = order[np.argsort(score[indices[order]], kind="stable")]
    # Cap the number of expensive mesh checks in the 30 Hz query.
    for item in order[:8]:
        j = indices[item]
        q = joints[j]
        hand = fk(d.base, q)
        ht = 14.5 * abs(hand[2, :3] @ rotation).sum()
        clearance = ht - hand[2, :3] @ off + float((hull @ hand[2, :3]).min())
        if clearance < 0.7:
            continue
        posed = hull @ hand[:3, :3].T + hand[:3, 3]
        if not has_clearance(v, posed, others, rotations, 5.0):
            continue
        for f in (0.2, 0.5, 0.8, 1.0):
            m = fk(d.base, q + f * (qa[item] - q))
            if not has_clearance(v, hull @ m[:3, :3].T + m[:3, 3], others, rotations, 4.0):
                break
        else:
            goal = goals[j].copy()
            goal[2] = ht + 1.6
            return Pose(goal, float(yaw[j]), float(PITCH[r[j]]), float(clearance))
