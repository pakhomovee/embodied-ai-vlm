"""Causal reference-wall avoidance during unloaded, high-noise motion."""

from functools import lru_cache

import numpy as np

from geometry import fk
from residual import anticipate, kernels

# Open and closed envelopes measured from PILOT's actual gripper meshes
# in the tool frame (mm). The base and intervening links are outside these
# boxes. Their true contacts still count in the independent physics monitor.
FIXED = np.array(
    [
        [[-0.2, -6.0, -5.0], [9.0, 7.0, 6.5]],
        [[1.0, -8.0, -34.0], [20.0, 10.0, -4.5]],
        [[4.0, -15.0, -60.0], [28.0, 16.0, -33.0]],
        [[-38.0, -21.0, -88.0], [8.0, 21.0, -61.0]],
        [[-37.0, -23.0, -114.0], [27.0, 61.0, -60.0]],
        [[-36.0, 60.0, -109.0], [19.0, 90.0, -65.0]],
    ]
)
OPEN = np.array(
    [
        [[-78.0, -6.0, -21.0], [-66.0, 7.0, -5.0]],
        [[-75.0, -8.0, -32.0], [-61.0, 8.0, -14.0]],
        [[-72.0, -11.0, -60.0], [-40.0, 11.0, -23.0]],
        [[-52.0, -24.0, -85.0], [-18.0, 25.0, -49.0]],
    ]
)
PINCHED = np.array(
    [
        [[-37.0, -6.0, -4.0], [-26.0, 7.0, 9.0]],
        [[-40.0, -8.0, -15.0], [-26.0, 8.0, -2.0]],
        [[-41.0, -11.0, -50.0], [-23.0, 11.0, -12.0]],
        [[-40.0, -24.0, -85.0], [-18.0, 25.0, -46.0]],
    ]
)


@lru_cache(32)
def boxes(jaw):
    a = np.clip((jaw - 15.0) / 29.0, 0.0, 1.0)
    moving = PINCHED * (1 - a) + OPEN * a
    return np.concatenate([FIXED, moving])


def closest(hand, centers, limits):
    """Conservative lower bound on clearance using the local box axes."""
    u = (centers - hand[:3, 3]) @ hand[:3, :3]
    d = limits[:, 0, None] - u[None, :, :]
    s = u[None, :, :] - limits[:, 1, None]
    half = np.abs(hand[:3, :3]).sum(0) * 14.5
    gaps = np.maximum(d, s) - half
    matrix = np.max(gaps, axis=2)
    part, cube = np.unravel_index(np.argmin(matrix), matrix.shape)
    axis = int(np.argmax(gaps[part, cube]))
    return (
        float(matrix[part, cube]),
        int(part),
        int(cube),
        axis,
        bool(s[part, cube, axis] > d[part, cube, axis]),
    )


def avoid(v, action):
    """Find a small bounded correction for a threatened face of the model.

    Forecast four response steps past the known delay. Hold the proposed
    issue for this forecast only, then use measured feedback again at the
    next command. No private noise or held-jitter state enters the estimate.
    """
    d = v.params.dynamics
    # Under the 2x process the projection is too noisy to steer by. Its
    # corrections actually increased reference contacts on matched layouts.
    if v.e.grip != -1 or not 7.0 <= max(d.sigma) < 9.0 or len(v.history) < 12 + d.delay:
        return action, None
    centers = v.e.pos[8:]
    current = v.e.hand[:3, 3]
    # No reach into the model half of the table on this transfer.
    if current[0] < 130.0 or abs(current[1]) > max(abs(centers[:, 1])) + 210.0:
        return action, None
    issue = action.arm * np.array(d.gain) + d.offset
    steps = d.delay + 4
    q = anticipate(v, issue, steps)
    hand = fk(d.base, q)
    if hand[0, 3] < min(centers[:, 0]) - 163.0:
        return action, None
    opening = round(44.0 if not action.close else max(15.0, v.jaw - 4.5 * steps))
    limits = boxes(opening)
    gap, part, cube, axis, high = closest(hand, centers, limits)
    margin = 1.8 * max(d.sigma)
    if gap >= margin:
        return action, None
    face = limits[part, int(high), axis]
    point = centers[cube]

    def distance(pose):
        rot = pose[:3, axis]
        value = (point - pose[:3, 3]) @ rot - face
        return value * (1.0 if high else -1.0) - 14.5 * np.abs(rot).sum()

    # The measured FIR maps this command to the future joint response.
    coef = kernels()[d.servo_ticks][0, :4].sum(0)
    gradient = np.array([(distance(fk(d.base, q + h)) - gap) / 0.12 for h in np.eye(5) * 0.12]) * coef
    # Orthogonal projection in joint units weighted by the slew limits.
    local = gradient * v.cap
    change = (margin - gap) * local * v.cap / (float(local @ local) + 0.45)
    adjusted = v.action(issue + change, action.close)
    if np.max(np.abs(adjusted.arm - action.arm)) < 0.015:
        return action, None
    details = dict(
        control=v.i,
        part=part,
        reference=cube + 8,
        gap_mm=round(gap, 3),
        horizon=steps,
        correction_deg=np.round(adjusted.arm - action.arm, 4).tolist(),
    )
    return adjusted, details


def rise_arc(v):
    """Screen an upward path before folding the empty arm over a partial wall.

    The correction finishes on the model side of the work. Starting elbow
    retraction here sweeps the fixed pad through level three. Rise at the
    shoulder and compare modest elbow adjustments against both walls.
    """
    e = v.e
    if (
        e.grip != -1
        or not v.close
        or max(v.params.dynamics.sigma) >= 1.0
        or e.hand[0, 3] < 250.0
        or e.pos[:8, 2].max() < 60.0
        or e.hand[2, 3] > e.pos[:8, 2].max() + 12.0
    ):
        return
    d = v.params.dynamics
    jaw = boxes(int(round(v.jaw)))
    options = []
    for blend in (0.0, 0.18, 0.32, 0.45):
        direction = np.array([0.0, -1.0, blend, 0.0, 0.0])
        gap = 1000.0
        for arc in np.arange(1.5, 55.0, 1.5):
            delta = arc * direction
            if np.any(v.last + delta < v.lower) or np.any(v.last + delta > v.upper):
                break
            pose = fk(d.base, v.q + delta)
            gap = min(gap, closest(pose, e.pos, jaw)[0])
            if gap < 2.5:
                break
            if pose[2, 3] > 196.0:
                options.append((gap - 0.16 * arc, float(arc), blend, gap))
                break
    if not options:
        return
    _, arc, blend, gap = max(options)
    return v.last.copy(), np.array([0.0, -1.0, blend, 0.0, 0.0]), arc, gap


def part_margin(vertices, starts, centers, rotations):
    """Lower bound on the gripper-to-cube distances in mm.

    One column per collision hull. A separating axis may be different
    for each part of the jaw and for each covered cube. The oriented
    29 mm boxes contain the actual rounded geometry. A positive return
    therefore guarantees at least this much geometric clearance in the
    sampled pose. A nonpositive value is treated as a blocked path.
    """
    if len(centers) == 0:
        return 1000.0
    if len(starts) == 0 or starts[0] != 0:
        return -np.inf
    local = np.einsum("nvi,nij->vnj", vertices[None, :, :] - centers[:, None, :], rotations)
    low = np.minimum.reduceat(local, starts, axis=0)
    high = np.maximum.reduceat(local, starts, axis=0)
    sep = np.max(np.maximum(low, -high), axis=2) - 14.5
    return float(sep.min())


def compact_departure(v):
    """Keep the jaw folded until opening will clear the reference.

    During a push from behind the new wall, the space on the far side
    can fit a closed gripper and still be too small for the moving jaw
    to open. Test the actual reach, then re-plan a short rising arc
    from the measured joints at each decision.
    """
    e = v.e
    d = v.params.dynamics
    if (
        not v.close
        or v.jaw > 14.0
        or e.grip != -1
        or e.hand[0, 3] < 247.0
        or max(d.sigma) > 1.0
        or v.recent_opposition
        or len(v.history) < 14
        or any(h[3] >= 0 or not h[2] for h in v.history[-14:])
    ):
        return
    point = e.pos[8:]
    outside = closest(e.hand, point, boxes(44))
    if outside[0] > 21.0:
        return
    # Both columns constrain the closed-jaw path. Also check the target
    # already issued while the native drive is still responding.
    hull = boxes(max(9, int(round(v.jaw))))
    options = []
    for fraction in (0.32, 0.18, 0.46, 0.60, 0.0):
        direction = np.array([0.0, -1.0, fraction, 0.0, 0.0])
        margin = 1000.0
        span = 0.0
        for advance in (2.0, 5.0, 9.0, 13.0, 17.0, 21.0, 25.0, 29.0, 33.0):
            q = v.q + advance * direction
            if np.any(v.last + advance * direction > v.upper) or np.any(
                v.last + advance * direction < v.lower
            ):
                break
            m = fk(d.base, q)
            gap = closest(m, e.pos, hull)[0]
            if gap < 1.4:
                break
            margin = min(margin, gap)
            span = advance
            if m[2, 3] > 194.0:
                break
        if span >= 5.0:
            options.append(
                (min(10.0, margin) + 0.42 * span - 1.8 * abs(fraction - 0.32), fraction, margin)
            )
    if not options:
        return
    _, fraction, margin = max(options)
    # Limit queued rotation even if the same route is still clear.
    lead = max(0.0, v.q[1] - v.last[1] - d.bias[1])
    angle = min(1.55, max(0.0, 12.0 - lead))
    q = v.last + angle * np.array([0.0, -1.0, fraction, 0.0, 0.0])
    return v.action(q, True), dict(
        operation="closed rise",
        control=v.i,
        opening_gap_mm=outside[0],
        margin_mm=margin,
        elbow_fraction=fraction,
    )
