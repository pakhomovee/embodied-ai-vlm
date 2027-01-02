"""Geometric recovery for a cube pinched high in the jaws.

This handles the exceptional case where a valid pinch is retained but the
fingertips would reach the table well before the cube. Search a tilted pose
for the current grip. Only issue regular feedback-driven arm commands.
"""

from dataclasses import dataclass
from math import atan2

import numpy as np

from clearance import part_margin
from geometry import fk, ik, wrap
from motion import Motion, bearing, norm, rel, sag, target
from soft_land import increment


def stationary_load(v, i):
    """A single measured velocity can oscillate under servo preload."""
    count = v.params.dynamics.delay + 7
    p = v.e.pos[i]
    return (
        v.e.grip == i
        and v.e.opposed_ticks >= 8 * count
        and len(v.history) >= count
        and not v.recent_hits & ~(1 << i)
        and all(
            h[2]
            and h[3] == i
            and norm(h[5][i] - p) < 0.48
            and norm(h[4] - v.e.hand[:3, 3]) < 0.52
            and max(abs(h[1][:5] - v.q)) < 0.32
            for h in v.history[-count:]
        )
    )


def grip_cloud(v):
    fixed, moving = v.grip_hulls
    f = v.e.finger
    hand = v.e.hand
    points = moving @ f[:3, :3].T + f[:3, 3]
    return np.vstack((fixed, (points - hand[:3, 3]) @ hand[:3, :3]))


@dataclass(frozen=True)
class Pose:
    xyz: np.ndarray
    angle: float
    tip: float
    room: float


def solution(v, i):
    d = v.params.dynamics
    e = v.e
    offset = rel(v, i)
    rotation = e.hand[:3, :3].T @ e.rot[i]
    vertices = grip_cloud(v)
    # Favor a reachable outer patch to keep the elbow within the
    # self-collision envelope as the wrist rolls down.
    radial, side = np.meshgrid(np.arange(245.0, 294.0, 6.0), np.radians(np.arange(-68.0, 69.0, 4.0)))
    xy = (
        d.base[:2]
        + np.column_stack((np.cos(side).ravel(), np.sin(side).ravel())) * radial.ravel()[:, None]
    )
    obs = [j for j, b in enumerate(e.pos) if j != i and b[2] > 0.0]
    other = e.pos[obs]
    orientations = e.rot[obs]
    near = np.linalg.norm(xy[:, None] - other[None, :, :2], axis=2).min(1)
    wall = np.linalg.norm(xy[:, None] - v.params.sites()[None, :, :2], axis=2).min(1)
    valid = (
        (xy[:, 0] > 118)
        & (xy[:, 0] < 293)
        & (abs(xy[:, 1]) < 224)
        & (abs(xy[:, 1]) > 93)
        & (near > 62)
        & (wall > 92)
    )
    choices = np.flatnonzero(valid)
    if not len(choices):
        return None
    m, b = np.meshgrid(
        np.radians(np.arange(30.0, 82.0, 4.0)), np.radians(np.arange(-140.0, 141.0, 10.0))
    )
    t, b = m.ravel(), b.ravel()
    z = np.stack((-np.sin(t) * np.cos(b), -np.sin(t) * np.sin(b), -np.cos(t)), axis=1)
    dz = 14.5 * abs(z @ rotation).sum(1)
    space = dz - z @ offset + np.min(z @ vertices.T, axis=1)
    turns = np.argsort(0.27 * np.abs(np.degrees(b) - v.q[4]) + 0.54 * np.degrees(t) - 0.5 * space)
    turns = [j for j in turns if space[j] > 0.6]
    if not turns:
        return None
    ranking = np.linalg.norm(xy - e.pos[i, :2], axis=1) - 0.35 * near
    # Do not exclude farther patches if they afford greater radius.
    choices = choices[np.argsort(ranking[choices])]
    comp = sag(v.gravity) - d.bias
    best = None
    for index in choices[:24]:
        point = xy[index]
        yaw = atan2(*(point - d.base[:2])[::-1])
        for j in turns[:95]:
            a = wrap(yaw + b[j])
            goal = np.r_[point, dz[j] + 1.6]
            q, slack = ik(d.base, goal, a, -offset[0], offset[1], offset[2], t[j])
            if (
                q[2] > 56.0
                or slack < 1.0
                or np.any(q + comp < v.lower + 0.25)
                or np.any(q + comp > v.upper - 0.25)
            ):
                continue
            hand = fk(d.base, q)
            ht = 14.5 * abs(hand[2, :3] @ rotation).sum()
            gap = ht - hand[2, :3] @ offset + (vertices @ hand[2, :3]).min()
            if gap < 0.7:
                continue
            # Check real mesh vertices against nearby cubes. Full swept
            # clearance and actual retained contact are still required.
            verts = vertices @ hand[:3, :3].T + hand[:3, 3]
            if any(np.min(np.max(np.abs(verts - s), axis=1)) < 21.0 for s in other):
                continue
            goal[2] = ht + 1.6
            cost = (
                ranking[index]
                + 0.28 * abs(q[4] - v.q[4])
                + 0.52 * np.degrees(t[j])
                - 0.62 * min(10.0, gap)
            )
            if best is None or cost < best[0]:
                # A large face of the camera housing can block a patch
                # even when each of its vertices misses the cube. Check
                # every convex part separately and sample the descent too.
                if part_margin(verts, v.hull_starts, other, orientations) < 5.0:
                    continue
                approach = goal.copy()
                approach[2] = 84.0
                qa, ua = ik(d.base, approach, a, -offset[0], offset[1], offset[2], min(0.70, t[j]))
                if ua < 0.25 or np.min(np.minimum(qa + comp - v.lower, v.upper - qa - comp)) < 0.1:
                    continue
                clear = True
                for f in (0.2, 0.5, 0.8, 1.0):
                    m = fk(d.base, q + f * (qa - q))
                    probe = vertices @ m[:3, :3].T + m[:3, 3]
                    if part_margin(probe, v.hull_starts, other, orientations) < 4.0:
                        clear = False
                        break
                if not clear:
                    continue
                best = cost, Pose(goal, a, t[j], gap)
            if gap > 2:
                break
        if best and best[0] < ranking[index] + 29:
            break
    return best[1] if best else None


class AngledStage:
    def __init__(self, v, i, plan):
        self.i = i
        self.plan = plan
        self.state = "raise"
        self.age = 0
        self.m = Motion()
        self.initial = v.e.pos[i].copy()
        self.yaw = bearing(v.e.hand)
        self.settle_target = None
        self.trim_start = 0
        self.trim_count = 0
        self.ready = False
        self.stop = None

    def change(self, name):
        self.age = 0
        self.state = name
        self.m = Motion()

    def act(self, v):
        self.age += 1
        i = self.i
        p = v.e.pos[i]
        off = rel(v, i)
        plan = self.plan
        if v.e.grip != i:
            self.stop = "lost"
            return v.action(v.last, True)
        if self.state == "raise":
            if p[2] > 80 and self.age >= 9:
                self.change("over")
            elif self.age > 65:
                self.stop = "cannot raise stage"
            else:
                return self.m.go(
                    v, target(self.initial, 91.0), self.yaw, off, True, 0.33, precision=True
                )
        if self.state == "over":
            aim = target(plan.xyz, 84.0)
            if norm(aim - p) < 7 and self.age > 14:
                self.change("lower")
            elif self.age > 162:
                self.stop = "cannot reach outer stage"
            else:
                return self.m.go(
                    v, aim, plan.angle, off, True, 0.38, tip=min(0.70, plan.tip), precision=True
                )
        if self.state == "lower":
            clearance = p[2] - 14.5 * abs(v.e.rot[i, 2]).sum()
            near = norm(p[:2] - plan.xyz[:2])
            room = min(norm(q[:2] - p[:2]) for b, q in enumerate(v.e.pos) if i != b and q[2] > 0.0)
            # A high-frequency contact response can produce a high
            # single-tick velocity with no net release motion. Confirm
            # stability across the entire arrival window before opening.
            prior = v.history[-(v.params.dynamics.delay + 5) :]
            stable = bool(prior) and all(h[3] == i and norm(p - h[5][i]) < 1.1 for h in prior)
            if (
                self.age > 10
                and near < 11.0
                and room > 48.0
                and clearance < 5.8
                and (norm(v.e.vel[i]) < 38.0 or stable and max(abs(v.dq)) < 6.0 and clearance < 3.5)
            ):
                self.ready = True
                return v.action(v.last, False)
            # A steep approach can exhaust the original IK trim, leaving
            # the cube just above a free patch. Move at the measured
            # inclination, with all pending targets settled between steps.
            if (
                self.age > 78
                and self.age <= 226
                and stable
                and room > 52.0
                and near < 10.0
                and not v.recent_table
                and not v.recent_hits & ~(1 << i)
                and v.e.opposed_ticks >= 48
            ):
                if (
                    4.8 < clearance < 11.0
                    and (max(abs(v.dq)) < 5.0 or stationary_load(v, i))
                    and self.trim_count < 5
                    and v.i - self.trim_start >= v.params.dynamics.delay + 10
                ):
                    vertices = grip_cloud(v)
                    height = float(np.min(vertices @ v.e.hand[2, :3]) + v.e.hand[2, 3])
                    request = min(0.85, clearance - 3.25, height - 0.65)
                    if request > 0.14:
                        delta = increment(v, i, -request)
                        if delta is not None:
                            self.settle_target = v.last + delta
                            self.trim_count += 1
                            self.trim_start = v.i
            if self.settle_target is not None and self.age <= 226:
                if v.recent_table or v.recent_hits & ~(1 << i) or near > 13.0 or room < 46.0:
                    self.settle_target = None
                else:
                    return v.action(self.settle_target, True)
            if self.age > 226:
                self.stop = "cannot seat angled load"
            else:
                return self.m.go(v, plan.xyz, plan.angle, off, True, 0.18, tip=plan.tip, precision=True)
        return v.action(v.last, True)
