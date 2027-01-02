"""Geometric planning in the Home frame. See geometry.py for analytic SO-101 IK."""

from math import atan2, cos, degrees, pi, radians, sin

import numpy as np

from geometry import face_angle, fk, ik, wrap
from residual import disturbance, sag


def norm(x):
    return float(np.sqrt(x @ x))


def turn(a):
    return (a + pi / 4) % (pi / 2) - pi / 4


def bearing(hand):
    return atan2(-hand[1, 0], -hand[0, 0])


def tilt(q):
    return radians(90 - (q[1] + q[2] + q[3] - 1.34 - 6.56 - 0.74))


def rel(v, i):
    return v.e.hand[:3, :3].T @ (v.e.pos[i] - v.e.hand[:3, 3])


def target(p, h):
    return np.array([p[0], p[1], h])


def solve(base, p, yaw, offset, wrist=92.0, tip=0.0):
    """Smallest outward tilt satisfying wrist and reach. Offsets in hand frame."""
    if tip == 0.0:
        radius = norm(p[:2] - base[:2])
        if radius < 122.0:
            tip = -radians(min(32.0, (122.0 - radius) * 0.59))
            q, s = ik(base, p, yaw, -offset[0], offset[1], offset[2], tip)
            if q[3] <= wrist + 1 and s >= 0.15:
                return q, tip, s
    for _ in range(15):
        q, s = ik(base, p, yaw, -offset[0], offset[1], offset[2], tip)
        if s >= 1.0 and q[3] <= wrist + 0.06:
            break
        if tip >= radians(53):
            break
        tip += radians(min(6.0, max(0.25, (1.0 - s) / 2.6, (q[3] - wrist) * 0.65)))
    return q, tip, s


def clear_margin(pos, rot, index, yaw, depth=20.0, ignore=-1):
    """Conservative open finger envelopes at the selected cube height."""
    # The moving finger sweeps outward up to ~78mm from the fixed frame.
    margin = 200.0
    x, y, z = pos[index]
    ca, sa = cos(yaw), sin(yaw)
    for j, (xx, yy, zz) in enumerate(pos):
        if j == index or j == ignore or zz < z - 23:
            continue
        if max(abs(xx - x), abs(yy - y)) > 95:
            continue
        a, b = (xx - x) * ca + (yy - y) * sa, -(xx - x) * sa + (yy - y) * ca
        theta = face_angle(rot[j]) - yaw
        c, s = cos(theta), sin(theta)
        r = 14.5 * (abs(c) + abs(s))
        for md, hw, hh in [(-depth - 5.0, 10.0, 8.0), (46.0 - depth, 33.0, 8.5)]:
            u = a - md
            gap = max(
                abs(u) - hw - r,
                abs(b) - hh - r,
                abs(u * c + b * s) - abs(c) * hw - abs(s) * hh - 14.5,
                abs(b * c - u * s) - abs(s) * hw - abs(c) * hh - 14.5,
            )
            margin = min(margin, gap)
    return margin


def carrier_margin(v, i, yaw):
    """The left-mounted camera housing can hit a tall column even when
    the tips are clear. Test the actual fixed gripper hulls in tool space."""
    e = v.e
    src = e.pos[i]
    ids = np.flatnonzero(
        (e.pos[:, 2] > src[2] + 25) & (((e.pos[:, :2] - src[:2]) ** 2).sum(1) < 152**2)
    )
    if not len(ids):
        return 100.0
    d = v.params.dynamics
    worst = 100.0
    for dz, depth in ((0.0, 21.0), (0.0, 15.0), (19.0, 19.0), (42.0, 20.0)):
        q, _, _ = solve(
            d.base,
            target(src, src[2] + dz),
            yaw,
            (-depth, 0.0, 1.0),
            min(93.0, v.upper[3] + d.bias[3] - 1.0),
        )
        hand = fk(d.base, q)
        xx = (e.pos[ids] - hand[:3, 3]) @ hand[:3, :3]
        half = abs(np.einsum("ij,njk->nik", hand[:3, :3].T, e.rot[ids])).sum(2) * 14.5
        for hx, hy in v.shell:
            worst = min(worst, float(np.max(np.maximum(xx - hy, hx - xx) - half, axis=1).min()))
    return worst


def transverse(v, goal):
    return goal[2] > 120.0 and max(v.params.dynamics.sigma) > 1.0


def approach_arc(v, i, yaw, wrist):
    """Check the opening sweep on the way to the pickup, not just its end."""
    from clearance import boxes, closest

    p = v.e.pos[i]
    delta = v.e.pos[:8] - p
    high = (delta[:, 2] > 35.0) & (np.linalg.norm(delta[:, :2], axis=1) < 150)
    if not high.any() or v.e.grip >= 0:
        return 100.0
    base = v.params.dynamics.base
    radius = norm(p[:2] - base[:2])
    h = p[2] + max(15.0, 46.0 - min(31.0, 0.94 * max(0.0, 128.0 - radius)))
    q = solve(base, target(p, h), yaw, (-21.0, 0.0, 1.0), wrist)[0]
    # Ground-contact cases below the current cube cannot block the swing.
    points = v.e.pos[:8][high]
    low = 100.0
    for alpha in np.linspace(0.06, 1.0, 14):
        m = fk(base, v.q + (q - v.q) * alpha)
        gap = closest(m, points, boxes(44))[0]
        low = min(low, gap)
    return low


def grasp_faces(v, i):
    """Compute source-dependent terms once per observation and supply."""

    d = v.params.dynamics
    base = d.base
    p = v.e.pos[i]
    orig = face_angle(v.e.rot[i])
    bias = np.array(d.bias)
    wrist = min(93.0, v.upper[3] + bias[3] - 1.0)
    faces = []
    for k in range(4):
        yaw = wrap(orig + k * pi / 2)
        gap = clear_margin(v.e.pos, v.e.rot, i, yaw)
        penalty = 0.0
        for z in (p[2], p[2] + 41):
            q, a, s = solve(base, target(p, z), yaw, (-19.5, 0.0, 0.6), wrist)
            penalty += max(0.0, 2.0 - s) * 6 + degrees(a) * 1.4 + 5 * max(0.0, q[2] - 56)
            penalty += np.maximum(0.0, np.maximum(q - bias - v.upper, v.lower - (q - bias))).sum() * 10
            if z == p[2]:
                pick = q
        base_cost = penalty + abs(pick[0] - v.q[0]) * 0.15 + abs(pick[4] - v.q[4]) * 0.16
        carrier = carrier_margin(v, i, yaw)
        terms = [max(0, 2 - gap) * 20, max(0, 4 - carrier) * 38]
        danger = max(d.sigma) > 1 and p[2] < 24.0 and carrier < 85.0 and v.e.pos[:8, 2].max() > 61.0
        if danger:
            # A landing at the nominal clear pose is insufficient if the
            # housing can sweep across an installed upper level on the way.
            arc = approach_arc(v, i, yaw, wrist)
            reserve = min(32.0, 15.0 + 1.45 * max(d.sigma))
            terms.append(36.0 * max(0.0, reserve - carrier))
            terms.append(9.0 * max(0.0, 5.0 - arc))
        if max(d.sigma) < 1 and p[2] < 24.0 and v.e.pos[:8, 2].max() > 61.0:
            arc = approach_arc(v, i, yaw, wrist)
            terms.append(50.0 * max(0.0, 4.0 - arc))
        if max(d.sigma) > 1:
            # A yaw that points a fully open jaw toward the model can hit
            # it even where the block's own footprint is well clear.
            axis = np.array([cos(yaw), sin(yaw)])
            finger = p[:2] + axis * 50.0
            back = p[:2] - axis * 25.0
            ref = v.e.pos[8:, :2]
            pad_gap = min(float(np.linalg.norm(ref - point, axis=1).min()) for point in (back, finger))
            terms.append(max(0, 78.0 - pad_gap) * 3)
            terms.append(2.0 * abs(pick[4]))
            # Include the back of the camera carrier and the open tip, not
            # only the pick center. These are calibrated in the tool frame.
            hand = fk(d.base, pick)
            guards = np.array(
                [
                    [0.0, 0.0, 6.0],
                    [-76.0, 0.0, -9.0],
                    [-5.0, 40.0, -70.0],
                    [8.0, 76.0, -74.0],
                    [-22.0, 74.0, -90.0],
                ]
            )
            points = guards @ hand[:3, :3].T + hand[:3, 3]
            distance = np.linalg.norm(points[:, None, :] - v.e.pos[None, 8:, :], axis=2).min(1)
            reserve = min(99.0, 47 + 4.7 * max(d.sigma))
            terms.append(9 * max(0.0, reserve - float(distance.min())))
            # Give the jaws lateral margin from completed work.
            for k, bp in enumerate(v.e.pos[:8]):
                if k == i or norm(bp[:2] - v.params.layout.copy) > 90:
                    continue
                terms.append(max(0.0, 43 - min(norm(finger - bp[:2]), norm(back - bp[:2]))) * 3)
        risk = None
        if max(d.sigma) >= 9 and p[2] < 24.0 and p[0] < 105.0:
            # At the near edge a radial miss tends to push an exposed
            # supply off the table. Compare transverse orientations and
            # point the closing sweep away from that edge when possible.
            weight = float(np.clip((185.0 - p[0]) / 76.0, 0.0, 1.0))
            risk = weight * (3.25 * abs(abs(pick[4]) - 90.0) + 125.0 * (1.0 + cos(yaw)))
            if gap < 0.0 or carrier < 0.0:
                risk += 300.0 * weight
        faces.append((yaw, gap, pick[4], base_cost, terms, risk))
    return faces


def approaches(v, i, goal, prefer=0.0, cache=None):
    """Combine a current four-face grasp calculation with the release bearing.

    The optional cache lives for one invocation of Expert.choose. Reuse
    neither body poses nor previous costs at the next control boundary.
    """
    d = v.params.dynamics
    if cache is None:
        cache = {}
    if i not in cache:
        cache[i] = grasp_faces(v, i)
    site = (*goal, prefer)
    if site not in cache:
        wrist = min(93.0, v.upper[3] + d.bias[3] - 1.0)
        cache[site] = solve(d.base, goal, prefer, (-14.5, 0.0, 0.0), wrist)[0][4]
    roll = cache[site]
    options = []
    risks = []
    side = v.e.pos[i, 2] < 25 and transverse(v, goal)
    for yaw, gap, pick, base, terms, risk in cache[i]:
        cost = base + abs(pick - roll) * 0.15
        for addition in terms:
            cost += addition
        if side:
            cost += 8 * abs(abs(pick) - 90)
        options.append((float(cost), yaw, gap))
        if risk is not None:
            risks.append(risk)
    if risks:
        # Change relative preferences among the usable faces only. Retain
        # the original object's best cost relative to other supply cubes.
        offset = min(o[0] + r for o, r in zip(options, risks)) - min(options)[0]
        options = [(cost + r - offset, y, g) for (cost, y, g), r in zip(options, risks)]
    return sorted(options)


class Motion:
    """Capped tracking. Trim only after pending motion reaches the chosen target."""

    def __init__(self):
        self.trim = np.zeros(5)
        self.previous = None
        self.ready = 0
        self.plan = None

    def go(self, v, p, yaw, offset, close, speed=1.0, *, tip=0.0, precision=False, lead=None):
        d = v.params.dynamics
        load = sag(v.gravity)
        comp = load - d.bias
        wrist = min(94.0, v.upper[3] - comp[3] - 0.8)
        q, tip, slack = solve(d.base, p, yaw, offset, wrist, tip)
        model = q + comp
        pending = v.pending()
        # Hold the nominal trajectory until the commanded position is known
        # to have reached the native servo, then trim the remaining error.
        slow = np.max(abs(v.dq)) < 6.0
        stable = self.previous is not None and max(abs(q - self.previous)) < 0.35
        target = model + self.trim
        arrived = abs(target - v.last) < 0.5
        for h in pending:
            arrived &= abs(h - v.last) < 0.5
        if precision and stable:
            self.ready = self.ready + 1 if np.all(arrived) and slow else 0
            residual = q - v.q
            gain = 0.065 if d.delay >= 3 else 0.10
            active = arrived & (abs(v.dq) < 6.0) & (abs(residual) < 6.0)
            self.trim += np.clip(residual * gain, -0.15, 0.15) * active
            self.trim = self.trim.clip(-3.0, 3.0)
        else:
            self.ready = 0
            if not precision:
                self.trim *= 0.93
        self.previous = q
        self.plan = (p.copy(), q.copy(), yaw, tip, slack)
        dest = np.clip(model + self.trim, v.lower, v.upper)
        if d.rho and not precision and v.e.grip < 0:
            # Disturbance bandwidth is separate from the task trajectory.
            # Always respect the same per-control cap on the final command.
            gain = 1.2 if max(d.sigma) >= 7 else 1.22 if d.delay == 0 else 1.45
            corrected = dest - disturbance(v, gain)
            # Account for known transport delay with causal position and velocity only.
            alpha = np.clip(abs(dest - v.last) / (3.5 * v.cap), 0.0, 1.0)
            desired = corrected * (1.0 - alpha) + dest * alpha
            return v.action(desired, close)
        diff = dest - v.last
        frac = max(1.0, float(np.max(abs(diff) / (v.cap * speed))))
        return v.action(v.last + diff / frac, close)


def flat_bearing(rot):
    """Bearing of a cube edge after the minimum rotation taking its up to Z.

    U is the nearest upward face normal. For a perpendicular edge A,
    Rodrigues' formula at the leveling rotation has horizontal component
    A.xy - U.xy*A.z/(1+U.z). Projection alone biases steep placements.
    """
    n = int(np.argmax(abs(rot[2])))
    up = rot[:, n] * np.sign(rot[2, n])
    a = rot[:, (n + 1) % 3]
    v = a[:2] - up[:2] * a[2] / (1.0 + up[2])
    return atan2(v[1], v[0])


def release_offset(v, i):
    """Relative heading in the same level frame as the analytic IK yaw."""
    from geometry import HOME_ZERO, TWIST

    heading = radians(v.q[4] + HOME_ZERO[4] - v.q[0] - HOME_ZERO[0]) - TWIST
    return turn(heading - flat_bearing(v.e.rot[i]))


def blocked_pick(v, i, approach):
    """Detect an off-target pad pinned to another cube or to the table.

    Require contact with the same obstruction on consecutive observations.
    Never infer a jam from a passing touch, a genuine opposed load or a
    supported cube sliding between the jaws.
    """
    e = v.e
    if (
        e.grip != -1
        or len(v.history) < 3
        or v.recent_opposition
        or max(v.params.dynamics.sigma) <= 1
        or v.jaw < 23.0
        or v.recent_hits & (1 << i)
    ):
        return
    position = e.hand[:3, 3]
    target = e.pos[i]
    point = (target - position) @ e.hand[:3, :3]
    far = abs(point[1]) > 15.0 or not 4.0 < -point[0] < 46.0 or abs(point[2]) > 27.0
    if not far:
        return
    past = v.history[-3:]
    if any(h[3] != -1 or h[6] & (1 << i) for h in past):
        return
    other = e.touched & 255 & ~(1 << i)
    for h in past:
        other &= h[6]
    if other:
        for j in range(8):
            if other & (1 << j) and 240.0 * max(v.pad_peak[j]) > 12.0:
                return dict(
                    source="other cube", obstruction=j, peak_N=float(240.0 * max(v.pad_peak[j]))
                )
    if (
        approach
        and e.hand_table
        and all(h[7] for h in past)
        and norm(target[:2] - position[:2]) > 48.0
        and position[2] < 22.0
    ):
        return dict(source="table", obstruction=-1, peak_N=None)
