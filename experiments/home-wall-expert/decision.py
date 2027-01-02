"""Pure helpers for the current physical snapshot. All lengths in millimetres."""

from dataclasses import dataclass

import numpy as np

from environment import Action
from geometry import fk
from motion import Motion, solve
from residual import sag
from scoring import TABLE


@dataclass(frozen=True, slots=True)
class Decision:
    action: Action
    phase: str
    body: int = -1
    cell: int = -1
    reason: str = ""
    stop: str | None = None
    check: tuple | None = None
    report: tuple = ()
    stroke: object | None = None
    pad: object | None = None


@dataclass(frozen=True, slots=True)
class Target:
    k: int
    support: int
    neighbor: int
    sign: float
    opposite: int
    point: np.ndarray
    anchor: np.ndarray


def subject(v, g, s, k):
    col, z = g.cells[k]
    point = g.sites[k]
    low = g.below[k]
    support = s.ids[low] if low >= 0 else TABLE
    peer = mate = -1
    sign = 0.0
    for other, (c, h) in enumerate(g.cells):
        if s.ids[other] < 0 or h != z or abs(c - col) != 1:
            continue
        if peer >= 0:
            mate = s.ids[other]
        else:
            peer = s.ids[other]
            sign = float(c - col)
    pos = v.e.pos
    anchor = point.copy()
    if 0 <= support < 8:
        anchor[:2] += 0.55 * (pos[support, :2] - point[:2])
    if peer >= 0:
        spacing = 28.74 if max(v.params.dynamics.sigma) > 1 or len(v.params.wall) >= 4 else 29.035
        anchor[1] = np.clip(pos[peer, 1] + spacing * sign, point[1] - 1.4, point[1] + 1.4)
        dx = pos[peer, 0] - point[0]
        if (
            support == TABLE
            and mate < 0
            and 1.65 < abs(dx) < 3.0
            and max(v.params.dynamics.sigma) > 1.0
        ):
            anchor[0] += np.clip(0.45 * dx, -1.0, 1.0)
        if mate >= 0:
            anchor[1] = np.clip(0.5 * (pos[peer, 1] + pos[mate, 1]), point[1] - 1.25, point[1] + 1.25)
    return Target(k, support, peer, sign, mate, point, anchor)


def trailing(records, pred, limit=None):
    count = 0
    for item in reversed(records):
        if limit is not None and count >= limit:
            break
        if not pred(item):
            break
        count += 1
    return count


def opened(v):
    """How many actual consecutive open requests have been issued?"""
    return trailing(v.history, lambda h: not h[2])


def grip_run(v, i):
    return trailing(v.history, lambda h: h[2] and h[3] == i)


def source_at_close(v):
    # Infer which physical cube the open hand surrounded as closure began.
    n = trailing(v.history, lambda h: h[2])
    if 0 < n < len(v.history):
        h = v.history[-n - 1]
        hand = fk(v.params.dynamics.base, h[1])
        center = hand[:3, 3] - hand[:3, 0] * 24.0
        dist = np.linalg.norm(h[5] - center, axis=1)
        i = int(dist.argmin())
        if dist[i] < 58.0:
            return i, n, h[5][i].copy(), hand
    hand = v.e.hand
    center = hand[:3, 3] - hand[:3, 0] * 19.0
    dist = np.linalg.norm(v.e.pos[:8] - center, axis=1)
    i = int(dist.argmin())
    return i, n, v.e.pos[i].copy(), hand


def physical_target(v, p, yaw, off, tip=0.0):
    d = v.params.dynamics
    comp = sag(v.gravity) - d.bias
    q, _, _ = solve(d.base, p, yaw, off, min(94.0, v.upper[3] - comp[3] - 0.8), tip)
    return q + comp


def move(v, p, yaw, offset, closed, speed=0.45, *, tip=0.0, fine=False):
    """Capped inverse kinematics. Estimate tracking error from arrived commands."""
    if not fine and v.e.grip < 0:
        return Motion().go(v, p, yaw, offset, closed, speed, tip=tip)
    d = v.params.dynamics
    comp = sag(v.gravity) - d.bias
    q, _, _ = solve(d.base, p, yaw, offset, min(94.0, v.upper[3] - comp[3] - 0.8), tip)
    request = q + comp
    if fine and len(v.history) > d.delay + 4:
        # A trim is only valid on channels where the physical observation
        # and the recent command window concern the same steady target.
        recent = np.asarray([r[0] for r in v.history[-d.delay - 4 :]])
        residual = q - v.q
        small = (abs(residual) < 5.0) & (abs(v.dq) < 8.0) & (np.ptp(recent, axis=0) < 0.68)
        reference = recent[:2].mean(0)
        trim = (reference - comp - v.q) + 0.08 * residual
        request += np.where(small, np.clip(trim, -3.0, 3.0), 0.0)
    diff = np.clip(request, v.lower, v.upper) - v.last
    ratio = max(1.0, float(np.max(abs(diff) / (v.cap * speed))))
    return v.action(v.last + diff / ratio, closed)


def protect(v):
    d = v.params.dynamics
    a = v.last.copy()
    a[1] = min(a[1], -55.0 - d.bias[1])
    a[2] = min(a[2], 14.0 - d.bias[2])
    return v.action(a, False)


def stopped(v, reason):
    return Decision(v.action(v.last, v.close), "stop", stop=reason, reason=reason)
