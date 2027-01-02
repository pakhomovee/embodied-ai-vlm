"""Vectorized independent checks of the 720 terminal physics samples.

No planner, inverse kinematics, jitter flags, phase state or online geometry
validator is used here. The only inputs are the episode, raw kinematic
samples, per-body contact masks and the declared tolerances.
"""

import numpy as np

SAMPLE = np.dtype(
    [
        ("pos", "f8", (8, 3)),
        ("rot", "f8", (8, 3, 3)),
        ("velocity", "f8", (8, 3)),
        ("spin", "f8", (8, 3)),
        ("hand_distance", "f8", (8,)),
    ]
)


def ensure(value, description):
    if not np.all(value):
        raise ValueError("final interval failed " + description)


def horizontal_limits(r, s, delta):
    """Signed separating-axis distance of two oriented cube faces."""
    normals = np.concatenate([r[:, :2, :], s[:, :2, :]], axis=2).transpose(0, 2, 1)
    length = np.linalg.norm(normals, axis=-1)
    eligible = np.hstack((np.abs(r[:, 2, :]) < 0.7, np.abs(s[:, 2, :]) < 0.7)) & (length > 1e-10)
    normals = normals / np.maximum(length[:, :, None], 1e-9)
    half = 14.5 * (np.abs(normals @ r[:, :2, :]).sum(2) + np.abs(normals @ s[:, :2, :]).sum(2))
    planes = np.abs((normals * delta[:, None, :]).sum(2)) - half
    return np.where(eligible, planes, -np.inf).max(1)


def verify_interval(p, raw, ticks, tolerance):
    """Verify identity, support, withdrawal and alignment at each physics tick."""
    if len(raw) != 720 or len(ticks) != 720:
        raise ValueError("a complete dwell requires 720 samples")
    for name in SAMPLE.names:
        ensure(np.isfinite(raw[name]), name)
    centers = raw["pos"]
    g = p.sites()
    # The tolerance balls of adjacent cells are disjoint. Solve the final
    # identity first and keep that assignment for the entire quiet interval.
    ids = np.argmin(np.linalg.norm(g[:, None] - centers[-1, None], axis=2), axis=1)
    ensure(len(np.unique(ids)) == p.n, "one-to-one assignment")
    ensure(tuple(p.colors[b] for b in ids) == p.target, "cell colors")
    bodies = centers[:, ids]
    rotations = raw["rot"][:, ids]
    residual = bodies - g
    horizontal = np.linalg.norm(residual[:, :, :2], axis=2)
    ensure(horizontal <= tolerance["grid"], "grid")
    ensure(np.abs(residual[:, :, 2]) <= tolerance["height"], "height")
    ensure(np.linalg.norm(raw["velocity"][:, ids], axis=2) <= 10.0, "linear speed")
    ensure(np.linalg.norm(raw["spin"][:, ids], axis=2) <= 0.2, "angular speed")
    ensure(raw["hand_distance"][:, ids] >= tolerance["clear"], "withdrawal")
    ensure((ticks["hit"] & 255) == 0, "arm contact")
    ensure((ticks["earned"][:, None] & (1 << ids)) != 0, "unverified pickup")
    spare = list(set(range(8)) - set(map(int, ids)))
    if spare:
        x, y = p.layout.copy
        inside = (np.abs(centers[:, spare, 0] - x) < 29.0) & (
            np.abs(centers[:, spare, 1] - y) < 14.5 * (1 + len(p.wall))
        )
        ensure(~inside, "extra prop")
    upright = np.abs(rotations[:, :, 2, :])
    ensure(upright.max(2) >= np.cos(np.radians(tolerance["tilt"])), "tilt")
    proj = (upright.argmax(2) + 1) % 3
    tm, cell = np.indices(proj.shape)
    axis = rotations[tm, cell, :, proj]
    yaw = (np.degrees(np.arctan2(axis[:, :, 1], axis[:, :, 0])) + 45.0) % 90.0 - 45.0
    ensure(abs(yaw) <= tolerance["yaw"], "yaw")
    previous = {}
    max_layer = max_gap = 0.0
    for ix, (col, level) in enumerate(p.cells):
        body = int(ids[ix])
        lower = int(ids[ix - 1]) if level else 16
        ensure((ticks["on"][:, body] & (1 << lower)) != 0, "support")
        if level:
            layer = np.linalg.norm(bodies[:, ix, :2] - bodies[:, ix - 1, :2], axis=1)
            ensure(layer <= tolerance["layer"], "layer")
            max_layer = max(max_layer, float(np.max(layer)))
        if (col - 1, level) in previous:
            left = previous[col - 1, level]
            vector = residual[:, ix, :2] - residual[:, left, :2]
            ensure(np.linalg.norm(vector, axis=1) <= tolerance["row"], "row alignment")
            gap = horizontal_limits(
                rotations[:, ix], rotations[:, left], bodies[:, ix, :2] - bodies[:, left, :2]
            )
            ensure(abs(gap) <= tolerance["gap"], "face spacing")
            max_gap = max(max_gap, float(np.max(abs(gap))))
        previous[col, level] = ix
        above = [j for j, (c, z) in enumerate(p.cells) if c == col and z >= level]
        center = bodies[:, above, :2].mean(1)
        for j in (ix - 1, ix) if level else (ix,):
            rel = center - bodies[:, j, :2]
            local = np.einsum("ti,tij->tj", rel, rotations[:, j, :2, :])
            ensure(14.5 - abs(local).max(1) >= tolerance["margin"], "substack balance")
    return dict(
        ticks=len(raw),
        ids=ids.tolist(),
        max_grid_mm=float(horizontal.max()),
        max_layer_mm=max_layer,
        max_gap_mm=max_gap,
    )
