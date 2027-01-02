"""Geometry-only checks prior to a run. A missing sampled path is recorded, never
used as evidence of an impossible scene or as a post-hoc exclusion.
"""

from __future__ import annotations

from collections import Counter
from math import atan2, degrees, pi

import numpy as np

from geometry import face_angle, fk, wrap
from motion import clear_margin, norm, solve, target
from params import ARM_HI, ARM_LO


def setup_point(v, b, yaw, z, grip=False):
    d = v.params.dynamics
    offset = (-14.5 if grip else -20.0, 0.0, 1.0)
    q, tilt, slack = solve(d.base, target(b, z), yaw, offset, min(93.0, v.upper[3] + d.bias[3] - 1.0))
    # Conservative native equilibrium approximation. Keep the hard joint
    # check separate from possible control saturation due to added bias.
    phys = min(float(np.min(q - ARM_LO)), float(np.min(ARM_HI - q)))
    issue = q - d.bias
    bounded = min(float(np.min(issue - v.lower)), float(np.min(v.upper - issue)))
    goal = fk(d.base, q)
    residual = norm(goal[:3, :3] @ np.array(offset) + goal[:3, 3] - target(b, z))
    return q, min(slack, phys), bounded, residual


def witness(v):
    e = v.e
    p = v.params
    s = p.sites()
    tests = []
    reach = []
    for i, c in enumerate(p.colors):
        angles = []
        for k in range(4):
            a = wrap(face_angle(e.rot[i]) + k * pi / 2)
            gap = clear_margin(e.pos, e.rot, i, a)
            best = 1e5
            bound = 1e5
            for h, loaded in [
                (54.0, False),
                (32.0, False),
                (15.0, False),
                (15.0, True),
                (42.0, True),
                (65.0, True),
            ]:
                q, slack, b, err = setup_point(v, e.pos[i], a, h, loaded)
                if err > 0.1 or q[2] > 60:
                    slack = -100
                best = min(best, slack)
                bound = min(bound, b)
            angles.append((min(best, gap), bound, a))
        margin, issue, bearing = max(angles)
        tests.append((i, c, float(margin), float(issue), float(bearing)))
    for k, site in enumerate(s):
        margin = 1e5
        bound = 1e5
        for h, closed in [
            (site[2] + 38, True),
            (site[2] + 18, True),
            (site[2] + 3, True),
            (site[2] + 7, False),
            (site[2] + 39, False),
        ]:
            q, slack, b, err = setup_point(v, site, 0.0, h, closed)
            margin = min(margin, slack if err < 0.1 else -100)
            bound = min(bound, b)
        reach.append((k, float(margin), float(bound)))
    available = Counter(c for _, c, gap, *_ in tests if gap >= 0)
    need = Counter(p.target)
    full = not (need - available) and all(x[1] >= 0 for x in reach)
    return dict(
        stock=tests,
        goals=reach,
        missing=dict(need - available),
        geometric=full,
        saturated=any(x[2] < 0 for x in reach) or any(x[3] < 0 for x in tests),
    )


def report(v):
    a = witness(v)
    q = fk(v.params.dynamics.base, v.q)
    a.update(
        fk_mm=norm(q[:3, 3] - v.e.hand[:3, 3]),
        hand_rotation_error=float(np.max(abs(q[:3, :3] - v.e.hand[:3, :3]))),
    )
    return a


class HandHull:
    """Reusable mesh witnesses for nominal sampled approach, exit and placement.

    SAPIEN's Pinocchio forward kinematics runs outside the dynamics scene.
    Collision support intervals are measured against each cube's three face
    normals, the table, and the world axes. A negative result is inconclusive
    (the finite sample can miss a different path).
    """

    def __init__(self, w):
        from scoring import pose_mm

        self.sim = w.sim
        self.pin = w.sim.arm.create_pinocchio_model()
        self.root = w.sim.arm.root_pose
        self.v = w.state()
        self.local = {}
        for l in w.sim.arm.links:
            if l.name in ("base_link", "shoulder_link"):
                continue
            for sh in l.get_collision_shapes():
                tf = pose_mm(sh.local_pose)
                verts = (sh.vertices * sh.scale * 1000) @ tf[:3, :3].T + tf[:3, 3]
                self.local.setdefault(l.index, []).append(verts)
        self.close = 15.35
        self.open = w.open
        self.flat = {
            i: (np.concatenate(v), np.cumsum([0] + [len(h) for h in v])[:-1])
            for i, v in self.local.items()
        }

    def vertices(self, q, jaw):
        from scoring import pose_mm

        joints = np.r_[np.r_[q, jaw] * self.sim.scale + self.sim.zero, 0.0]
        self.pin.compute_forward_kinematics(joints)
        for idx, (v, start) in self.flat.items():
            m = pose_mm(self.root * self.pin.get_link_pose(idx))
            yield idx, v @ m[:3, :3].T + m[:3, 3], start

    def clear(self, q, jaw, pos, rot):
        world_ext = abs(rot).sum(2) * 14.5
        for idx, v, start in self.vertices(q, jaw):
            if not v.size:
                continue
            if np.min(v[:, 2]) < -0.01:
                return False
            lo = np.minimum.reduceat(v, start, axis=0)
            hi = np.maximum.reduceat(v, start, axis=0)
            # Fast world-space separation followed by rotated face tests.
            hit = (
                ((pos + world_ext)[None, :, :] > lo[:, None, :])
                & ((pos - world_ext)[None, :, :] < hi[:, None, :])
            ).all(2)
            for a, b in np.argwhere(hit):
                end = start[a + 1] if a + 1 < len(start) else len(v)
                cloud = (v[start[a] : end] - pos[b]) @ rot[b]
                if not ((cloud.min(0) >= 14.5) | (cloud.max(0) <= -14.5)).any():
                    return False
        return True

    def path(self, points, pos, rot):
        prev = None
        for q, j in points:
            if np.any(q < ARM_LO) or np.any(q > ARM_HI):
                return False
            a = np.r_[q, j]
            steps = 1 if prev is None else max(1, int(np.ceil(np.max(abs(a - prev)) / 3.0)))
            for h in range(1, steps + 1):
                sample = a if h == steps else prev + (a - prev) * (h / steps)
                if not self.clear(sample[:5], sample[5], pos, rot):
                    return False
            prev = a
        return True

    def options(self, src, k, free, placed, alternate=0, stage=None):
        v = self.v
        g = v.params.sites()
        pos = np.vstack([v.e.pos[list(free) + list(range(8, len(v.e.pos)))], g[placed]])
        rot = np.concatenate(
            [
                v.e.rot[list(free) + list(range(8, len(v.e.pos)))],
                np.tile(np.eye(3), (len(placed), 1, 1)),
            ]
        )
        goal = g[k] if stage is None else stage
        start = v.e.pos[src]

        def q(p, h, yaw, closed):
            vec, phys, b, err = setup_point(v, p, yaw, h, closed)
            if min(phys, b) < 0 or err > 0.1:
                raise ValueError("limit")
            return vec, self.close if closed else self.open

        h = max(68.0, goal[2] + (37.0, 28.0, 32.0, 24.0)[alternate])
        finish = [0.0, np.pi / 2, -np.pi / 2, 0.0][alternate]
        if abs(finish) > 0.1 and any(
            abs(g[i, 2] - goal[2]) < 19 and norm(g[i, :2] - goal[:2]) < 72 for i in placed
        ):
            finish = 0.0
        # Match only bodies that still exist in this partial scene.
        testpos = np.vstack([start, pos])
        testrot = np.concatenate([v.e.rot[src : src + 1], rot])
        for j in sorted(range(4), key=lambda j: abs(wrap(face_angle(v.e.rot[src]) + j * pi / 2))):
            a = wrap(face_angle(v.e.rot[src]) + j * pi / 2)
            if clear_margin(testpos, testrot, 0, a) < 0:
                continue
            try:
                startpath = [q(start, z, a, False) for z in (62.0, 37.0, 15.0)]
                exitpath = [q(start, z, a, True) for z in (15.0, 37.0, 62.0, h)]
                points = startpath + exitpath
                # Transport the carried cube above already installed layers.
                # Sample on an arc outside the near-base folded region.
                b = v.params.dynamics.base
                r0 = norm(start[:2] - b[:2])
                r1 = norm(goal[:2] - b[:2])
                p0 = atan2(*(start[:2] - b[:2])[::-1])
                p1 = atan2(*(goal[:2] - b[:2])[::-1])
                for f in np.linspace(0.125, 1.0, 8):
                    az = p0 + wrap(p1 - p0) * f
                    r = r0 + f * (r1 - r0)
                    nxt = b[:2] + r * np.array([np.cos(az), np.sin(az)])
                    if (
                        (np.linalg.norm(pos[:, :2] - nxt, axis=1) < 42.0) & (pos[:, 2] > h - 34.0)
                    ).any():
                        raise ValueError("carry clearance")
                    points.append(q(nxt, h, a * (1 - f) + finish * f, True))
                points.extend(
                    q(goal, z, finish, True) for z in (h - 10.0, goal[2] + 14.0, goal[2] + 3.0)
                )
                points.extend(
                    q(goal, z, finish, False)
                    for z in (goal[2] + 4.0, goal[2] + 17.0, goal[2] + (40 if not alternate else 28))
                )
            except ValueError:
                continue
            if self.path(points, pos, rot):
                yield dict(
                    cell=k,
                    body=src,
                    pick_yaw=degrees(a),
                    place_yaw=degrees(finish),
                    carry_mm=h,
                    samples=len(points),
                )

    def sequence(self, allow_stage=True):
        from dataclasses import replace

        # Two directions check whether a selected order leaves space to open.
        p = self.v.params
        longest = []
        for order, prefer_center in [(1, False), (-1, False), (1, True), (-1, True)]:
            free = list(range(8))
            plan = []
            placed = []
            if prefer_center:
                free.sort(key=lambda i: np.linalg.norm(self.v.e.pos[i, :2] - p.layout.copy))
            for k in sorted(range(p.n), key=lambda k: (p.cells[k][1], order * p.cells[k][0])):
                option = next(
                    (
                        route
                        for alt in range(4)
                        for i in free
                        if p.target[k] == p.colors[i]
                        for route in self.options(i, k, [x for x in free if x != i], placed, alt)
                    ),
                    None,
                )
                if option is None:
                    break
                plan.append(option)
                free.remove(option["body"])
                placed.append(k)
            if len(plan) > len(longest):
                longest = plan
            if len(longest) == p.n:
                break
        if allow_stage and len(longest) < p.n:
            # Some supplies are reachable only before their neighboring wall
            # gets tall. Check an early staging leg in the geometry model and
            # repeat the sweep with the staged pose on the table. Never mutate
            # the physical scene, joint state or controller.
            e = self.v.e
            left = set(range(p.n)) - {r["cell"] for r in longest}
            used = [r["body"] for r in longest]
            candidates = [
                j for j in range(8) if j not in used and p.colors[j] in [p.target[k] for k in left]
            ]
            for prefix in range(len(longest)):
                placed = [r["cell"] for r in longest[:prefix]]
                remain = [j for j in range(8) if j not in used[:prefix]]
                for src in candidates:
                    free = [i for i in remain if i != src]
                    for x in (163.0, 212.0, 140.0, 250.0, 190.0):
                        for y in (190.0, -190.0, 130.0, -130.0, 165.0, -165.0, 106.0, -106.0):
                            goal = np.array([x, y, 14.5])
                            if not 145 < norm(goal[:2] - p.dynamics.base[:2]) < 253:
                                continue
                            if min(norm(goal[:2] - o[:2]) for o in [*e.pos[remain], *p.sites()]) < 58:
                                continue
                            trial = next(self.options(src, 0, free, placed, stage=goal), None)
                            if trial is None:
                                continue
                            pos = e.pos.copy()
                            rot = e.rot.copy()
                            pos[src] = goal
                            rot[src] = np.eye(3)
                            original = self.v
                            try:
                                self.v = replace(original, e=replace(e, pos=pos, rot=rot))
                                plan = longest[:prefix].copy()
                                done = placed.copy()
                                avail = remain.copy()
                                for k in [r["cell"] for r in longest[prefix:]] + sorted(
                                    left, key=lambda k: p.cells[k][1]
                                ):
                                    hit = next(
                                        (
                                            route
                                            for alt in range(4)
                                            for i in avail
                                            if p.target[k] == p.colors[i]
                                            for route in self.options(
                                                i, k, [b for b in avail if b != i], done, alt
                                            )
                                        ),
                                        None,
                                    )
                                    if hit is None:
                                        break
                                    plan.append(hit)
                                    done.append(k)
                                    avail.remove(hit["body"])
                            finally:
                                self.v = original
                            if len(plan) == p.n:
                                trial.pop("cell")
                                return dict(
                                    witness=plan,
                                    complete=True,
                                    stage=dict(**trial, after=prefix, xyz=goal.tolist()),
                                )
        return dict(witness=longest, complete=len(longest) == p.n)


if __name__ == "__main__":
    import json
    import sys

    from environment import WallCopyTask, WallEnvConfig

    for seed in map(int, sys.argv[1:]):
        w = WallCopyTask(WallEnvConfig(seed))
        print(json.dumps(dict(seed=seed, n=w.p.n, **report(w.state()), **HandHull(w).sequence())))
