"""Independent 240 Hz physical evidence and whole-wall scoring.

Everything here is derived from bodies, not from the controller's plan. World
positions in mm; angular speed in rad/s. Support is a bitset per upper cube.
"""

import math
from dataclasses import dataclass

import numpy as np
import sapien

FIXED = "gripper_link"
MOVING = "moving_jaw_so101_v1_link"
FRAME = "gripper_frame_link"
TABLE = 16
TABLE_BIT = 1 << TABLE
IMPULSE = 1e-8
DWELL = 720


def pose_mm(pose):
    a = pose.to_transformation_matrix().astype(float)
    a[:3, 3] *= 1000
    return a


@dataclass(frozen=True)
class Tolerance:
    grid: float = 3.0
    layer: float = 2.0
    row: float = 3.0
    height: float = 2.0
    tilt: float = 3.0
    yaw: float = 5.0
    gap: float = 0.65  # rounded hull, numerical tolerance in mm, zero pitch allowance
    margin: float = 2.0
    clear: float = 40.0  # pad reference distance from nearest cube center
    settle: int = 24


@dataclass(slots=True)
class Evidence:
    pos: np.ndarray
    rot: np.ndarray
    vel: np.ndarray
    spin: np.ndarray
    hand: np.ndarray
    finger: np.ndarray
    on: list
    touched: int
    hand_table: bool
    grip: int
    load: np.ndarray
    quiet: np.ndarray
    close_by: np.ndarray
    # Separate physical-load evidence for the simulator's withdrawal rule.
    loaded_on: list | None = None
    # Contiguous quiet, arm-clear ticks observed from the actual contacts.
    steady: np.ndarray | None = None
    # Physical impulses between the side faces of supply cubes, N s.
    lateral: dict | None = None
    # Consecutive raw physics samples with unambiguous opposed contact.
    # Calculated before scoring and independent of the motor pipeline.
    opposed_ticks: int = 0

    def settled(self, ids, required):
        return all(
            self.clear(i) and self.quiet[i] and (self.steady is None or self.steady[i] >= required)
            for i in ids
            if i >= 0
        )

    def support(self, i, j):
        return bool(self.on[i] & (1 << int(j)))

    def clear(self, i):
        return not (self.touched & (1 << int(i)))


class Contacts:
    def __init__(self, sim):
        self.scene = sim.scene
        self.cubes = sim.cubes
        self.bodies = [
            e.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent) for e in sim.cubes
        ]
        self.masses = np.array([b.mass * 1e3 for b in self.bodies])
        self.ids = {b: i for i, b in enumerate(self.bodies)}
        self.table = next(
            c for c in self.scene.physx_system.rigid_static_components if c.entity.name == "laminate"
        )
        self.arm = {l: l.name for l in sim.arm.links}
        self.links = {l.name: l for l in self.arm}
        self.hulls = []
        for b in self.bodies:
            (s,) = b.get_collision_shapes()
            m = pose_mm(s.local_pose)
            self.hulls.append((s.vertices * s.scale * 1000) @ m[:3, :3].T + m[:3, 3])
        self.half = abs(np.array(self.hulls)).max(axis=1)
        self.idx = np.arange(len(self.cubes))
        self.steady = np.zeros(len(self.cubes), dtype=np.int32)
        self.bits = 1 << self.idx
        self.previous_grip = -1
        self.opposed_ticks = 0

    def read(self):
        n = len(self.cubes)
        mat = np.array([c.pose.to_transformation_matrix() for c in self.cubes], float)
        pos = mat[:, :3, 3] * 1000
        rot = mat[:, :3, :3]
        vel = np.array([b.linear_velocity for b in self.bodies], float) * 1000
        spin = np.array([b.angular_velocity for b in self.bodies], float)
        quiet = ((vel * vel).sum(1) <= 100) & ((spin * spin).sum(1) <= 0.04)
        hand = pose_mm(self.links[FRAME].entity_pose)
        finger = pose_mm(self.links[MOVING].entity_pose)
        # Conservative distances to the pad frame, moving jaw tip and pivot.
        tip = finger[:3, 3] - finger[:3, 1] * 70
        close_by = np.minimum(((pos - hand[:3, 3]) ** 2).sum(1), ((pos - tip) ** 2).sum(1)) ** 0.5
        on = [0] * n
        loaded_on = [0] * n
        touched = 0
        grip = -1
        hand_table = False
        load = np.zeros((n, 2))
        normals = {}
        lateral = {}
        for contact in self.scene.get_contacts():
            a, b = contact.bodies
            i = self.ids.get(a, -1)
            j = self.ids.get(b, -1)
            if i < 0 and j < 0:
                if (a == self.table and b in self.arm) or (b == self.table and a in self.arm):
                    hand_table |= any(p.separation <= 1e-5 for p in contact.points)
                continue
            sign = 1
            if i < 0 or (j >= 0 and pos[i, 2] < pos[j, 2]):
                i, j = j, i
                b = a
                sign = -1
            if b == self.table:
                if any(p.separation <= 1e-5 and sign * p.normal[2] >= 0.9 for p in contact.points):
                    on[i] |= TABLE_BIT
                elif any(
                    pt.separation <= 5e-5
                    and sign * pt.normal[2] >= 0.9
                    and abs(float(pt.normal @ pt.impulse)) > IMPULSE
                    for pt in contact.points
                ):
                    loaded_on[i] |= TABLE_BIT
            elif j >= 0:
                if pos[i, 2] - pos[j, 2] < 12:
                    if i < 8 and j < 8:
                        impulse = sum(
                            abs(float(pt.normal @ pt.impulse))
                            for pt in contact.points
                            if abs(pt.normal[2]) < 0.45
                        )
                        if impulse > IMPULSE:
                            lateral[min(i, j), max(i, j)] = impulse
                    continue
                ax = int(np.argmax(abs(rot[j, 2])))
                up = rot[j, :, ax] * np.sign(rot[j, 2, ax])
                for p in contact.points:
                    if p.separation > 5e-5:
                        continue
                    normal = p.normal * sign
                    if (
                        normal[2] >= 0.9
                        and normal @ up > 0.9
                        and abs((p.position * 1000 - pos[j]) @ up - self.half[j, ax]) <= 1.0
                    ):
                        if p.separation <= 1e-5:
                            on[i] |= 1 << j
                            break
                        if abs(float(p.normal @ p.impulse)) > IMPULSE:
                            loaded_on[i] |= 1 << j
            elif b in self.arm:
                name = self.arm[b]
                jaw = 0 if name == FIXED else 1 if name == MOVING else -1
                for p in contact.points:
                    normal = p.normal
                    impulse = abs(float(normal @ p.impulse))
                    if p.separation <= 1e-5 or impulse > IMPULSE:
                        touched |= 1 << i
                    if jaw >= 0 and impulse > IMPULSE:
                        load[i, jaw] += impulse
                        if i < 8:
                            normals.setdefault((i, jaw), []).append(normal * sign)
        for i, jaw in normals:
            if jaw == 0 and any(a @ b < 0 for a in normals[(i, 0)] for b in normals.get((i, 1), ())):
                grip = i if grip == -1 else -2  # split/ambiguous load is never a verified grasp
        self.steady = np.where(quiet & ((touched & self.bits) == 0), self.steady + 1, 0)
        self.opposed_ticks = (
            (1 + self.opposed_ticks if grip == self.previous_grip else 1) if grip >= 0 else 0
        )
        self.previous_grip = grip
        return Evidence(
            pos,
            rot,
            vel,
            spin,
            hand,
            finger,
            on,
            touched,
            hand_table,
            grip,
            load,
            quiet,
            close_by,
            [a | b for a, b in zip(on, loaded_on)],
            self.steady,
            lateral,
            self.opposed_ticks,
        )


def pose_angles(rot):
    """Tilt from nearest upright cube symmetry, yaw modulo ninety degrees."""
    ax = abs(rot[:, 2, :]).argmax(1)
    idx = np.arange(len(ax))
    tilt = np.degrees(np.arccos(np.minimum(1.0, abs(rot[idx, 2, ax]))))
    face = (ax + 1) % 3
    yaw = (np.degrees(np.arctan2(rot[idx, 1, face], rot[idx, 0, face])) + 45) % 90 - 45
    return tilt, yaw


def chain_reaches_table(on, i):
    bits = on[i]
    for _ in range(8):
        if bits & TABLE_BIT:
            return True
        if not bits:
            return False
        i = (bits & -bits).bit_length() - 1
        bits = on[i]
    return False


class JitterGate:
    """Shared simulator rule per individual grasp, independent of solver and controller."""

    def __init__(self, p):
        self.x, self.y = p.layout.copy
        self.w = len(p.wall)
        self.events = []
        self.locked = -1
        self.candidate = -1
        self.count = self.loss = self.withdrawn = 0

    @property
    def suppressed(self):
        return self.locked >= 0

    def step(self, e, t):
        i = e.grip
        self.count = (self.count + 1 if self.candidate == i else 1) if i >= 0 else 0
        self.candidate = i
        if self.count >= 8 and i != self.locked:
            self.locked = i
            self.loss = self.withdrawn = 0
            self.events.append((t, i, "opposed"))
        k = self.locked
        if k < 0:
            return
        if i == k:
            self.loss = self.withdrawn = 0
            return
        self.loss += 1
        if self.loss < 8:
            return
        x, y, z = e.pos[k]
        supported = (
            abs(x - self.x) < 23
            and abs(y - self.y) < 14.5 * self.w + 12
            and chain_reaches_table(e.loaded_on if e.loaded_on is not None else e.on, k)
        )
        if e.clear(k) and e.close_by[k] > 32 and e.quiet[k]:
            self.withdrawn += 1
        else:
            self.withdrawn = 0
        # Time bound prevents a pinned or misaligned body from suppressing noise indefinitely.
        if (
            not supported
            or self.withdrawn >= 24
            or self.loss >= 8 * 39
            or i >= 0
            or e.touched & ~(1 << k) & 255
        ):
            self.events.append(
                (
                    t,
                    k,
                    "loss"
                    if not supported
                    else "withdrawn"
                    if self.withdrawn >= 24
                    else "bound"
                    if self.loss >= 312
                    else "other",
                )
            )
            self.locked = -1
            self.loss = self.withdrawn = 0


@dataclass
class Inspection:
    ids: tuple
    valid: tuple
    issues: tuple
    grid: tuple
    pair: tuple
    row: tuple
    gap: tuple
    yaw: tuple
    tilt: tuple
    margin: tuple
    extra: tuple

    @property
    def count(self):
        return sum(self.valid)

    @property
    def complete(self):
        return all(self.valid) and not self.extra


def face_gap(pos, rot, i, j):
    """Separating-axis clearance of the nominal upright boxes in the table plane."""
    delta = pos[j, :2] - pos[i, :2]
    # Support radius is the projection of the unrounded faces along a candidate normal.
    normals = np.concatenate([rot[k, :2, :].T[abs(rot[k, 2, :]) < 0.7] for k in (i, j)])
    if not normals.size:
        return 99.0
    normals = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
    rad = sum(abs(normals @ rot[k, :2, :]).sum(1) * 14.5 for k in (i, j))
    return float(np.max(abs(normals @ delta) - rad))


class WallGeometry:
    def __init__(self, p, tol=None):
        self.p = p
        self.tol = tol or Tolerance()
        self.sites = p.sites()
        self.cells = p.cells
        self.below = tuple(k - 1 if z else -1 for k, (_, z) in enumerate(self.cells))
        self.side = tuple(
            self.cells.index((j - 1, z)) if (j - 1, z) in self.cells else -1 for j, z in self.cells
        )
        self.upper = tuple(
            tuple(k for k, (c, l) in enumerate(self.cells) if j == c and l >= z) for j, z in self.cells
        )
        self.color = np.array(p.colors)
        self.want = np.array(p.target)

    def inspect(self, e, grasped=None, quiet=True, exclude=-1):
        """Match disjoint capture regions, then check every cell and supporting interface."""
        tol = self.tol
        delta = e.pos[None, :8, :] - self.sites[:, None, :]
        dist2 = (delta * delta).sum(-1)
        if exclude >= 0:
            dist2[:, exclude] = 1.0e20
        ids = np.argmin(dist2, axis=1)
        ids[dist2[np.arange(len(ids)), ids] > 14.4**2] = -1
        ids = tuple(map(int, ids))
        tilt, yaw = pose_angles(e.rot[:8])
        grid = []
        pair = []
        row = []
        gap = []
        margin = []
        valid = []
        issues = []
        for k, i in enumerate(ids):
            d = self.below[k]
            l = self.side[k]
            sub = ids[d] if d >= 0 else TABLE
            bad = []
            err = dz = dp = dr = dg = cm = 0.0
            if i < 0:
                bad.append("empty")
            else:
                err = math.hypot(*delta[k, i, :2])
                dz = abs(delta[k, i, 2])
                if self.want[k] != self.color[i]:
                    bad.append("color")
                if grasped is not None and not (grasped & (1 << i)):
                    bad.append("ungrasped")
                if err > tol.grid:
                    bad.append("grid")
                if dz > tol.height:
                    bad.append("height")
                if tilt[i] > tol.tilt:
                    bad.append("tilt")
                if abs(yaw[i]) > tol.yaw:
                    bad.append("yaw")
                if sub < 0 or not e.support(i, sub):
                    bad.append("support")
                if sub not in (-1, TABLE):
                    dp = math.hypot(*(e.pos[i, :2] - e.pos[sub, :2]))
                    if dp > tol.layer:
                        bad.append("layer")
                if l >= 0 and ids[l] >= 0:
                    j = ids[l]
                    dr = math.hypot(*(delta[k, i, :2] - delta[l, j, :2]))
                    dg = face_gap(e.pos, e.rot, i, j)
                    if abs(dg) > tol.gap:
                        bad.append("gap")
                    if dr > tol.row:
                        bad.append("row")
                # All blocks have equal measured mass by construction.
                group = [ids[a] for a in self.upper[k] if ids[a] >= 0]
                center = e.pos[group, :2].mean(0)
                cm = 14.5 - max(
                    float(np.max(abs((center - e.pos[a, :2]) @ e.rot[a, :2, :])))
                    for a in ([i, sub] if sub not in (-1, TABLE) else [i])
                )
                if cm < tol.margin:
                    bad.append("balance")
                if quiet and (not e.clear(i) or not e.quiet[i]):
                    bad.append("moving")
            grid.append(err)
            pair.append(dp)
            row.append(dr)
            gap.append(dg)
            margin.append(cm)
            issues.append(tuple(bad))
            valid.append(not bad)
        x, y = self.p.layout.copy
        extras = tuple(
            i
            for i in range(8)
            if i != exclude
            and i not in ids
            and abs(e.pos[i, 0] - x) < 29
            and abs(e.pos[i, 1] - y) < 14.5 * len(self.p.wall) + 14.5
        )
        return Inspection(
            ids,
            tuple(valid),
            tuple(issues),
            tuple(grid),
            tuple(pair),
            tuple(row),
            tuple(gap),
            tuple(yaw),
            tuple(tilt),
            tuple(margin),
            extras,
        )


class Score:
    """No access to the expert, phase or motor gate."""

    def __init__(self, p, initial, tol=None):
        self.g = WallGeometry(p, tol)
        self.ticks = self.dwell = self.best = 0
        self.grasped = 0
        self.end = None
        self.start = initial.pos[8:].copy()
        self.ref_chain = [8 + k - 1 if z else TABLE for k, (_, z) in enumerate(p.cells)]
        self.ref_support = tuple(1 << k for k in self.ref_chain)
        self.ref_max = 0.0
        self.n = p.n
        self.horizon = p.horizon
        self.since = np.zeros(8, int)
        self.last_rel = np.zeros((8, 3))
        self.first_grasp = {}
        self.last = None
        self.resets = []

    def changed_reference(self, e):
        """Body identity and separation, independent of control or release state.

        Resting contacts can be omitted when PhysX sleeps a body. In that
        case test the original faces geometrically instead of demanding a
        nonzero impulse on every tick.
        """
        for i, expected in enumerate(self.ref_support, 8):
            contacts = e.on[i]
            if contacts & expected:
                continue
            if contacts:
                return True
            low = self.ref_chain[i - 8]
            if low == TABLE:
                gap = e.pos[i, 2] - 14.5 * abs(e.rot[i, 2]).sum()
            else:
                normal = e.rot[low, :, 2]
                gap = (e.pos[i] - e.pos[low]) @ normal - 14.5 * (1.0 + abs(normal @ e.rot[i]).sum())
            if abs(gap) > 1.0:
                return True
        return False

    def step(self, e):
        self.ticks += 1
        drift = e.pos[8:] - self.start
        shift = float(np.max((drift * drift).sum(1))) ** 0.5
        self.ref_max = max(shift, self.ref_max)
        if shift > 10:
            self.end = "reference moved"
        elif self.changed_reference(e):
            self.end = "reference structure"
        elif e.touched >> 8 or shift > 0.5:
            if np.any(abs(e.rot[8:, 2, 2]) < 0.94) or any(
                abs(e.pos[8 + i, 2] - self.start[i, 2]) > 3.5 for i in range(self.n)
            ):
                self.end = "reference structure"
        if not np.isfinite(e.pos).all():
            self.end = "invalid state"
        if self.end:
            return
        i = e.grip
        if i >= 0:
            rel = e.hand[:3, :3].T @ (e.pos[i] - e.hand[:3, 3])
            if math.dist(rel, self.last_rel[i]) < 1.25:
                self.since[i] += 1
            else:
                self.since[i] = 1
            self.last_rel[i] = rel
            if self.since[i] >= 8 and not e.on[i] and e.pos[i, 2] > 19.5:
                self.grasped |= 1 << i
                self.first_grasp.setdefault(i, self.ticks)
            self.since[:i] = 0
            self.since[i + 1 :] = 0
        else:
            self.since.fill(0)
        valid = False
        if self.grasped.bit_count() >= self.n and not e.touched & 255:
            near = e.pos[:8] - self.g.sites[0]
            if np.min((near * near).sum(1)) <= self.g.tol.grid**2 + self.g.tol.height**2:
                self.last = self.g.inspect(e, self.grasped)
                valid = (
                    self.last.complete and np.min(e.close_by[list(self.last.ids)]) >= self.g.tol.clear
                )
        if not valid and self.dwell:
            self.resets.append((self.ticks, self.dwell))
        self.dwell = self.dwell + 1 if valid else 0
        self.best = max(self.best, self.dwell)
        if self.dwell >= DWELL:
            self.end = "success"
        elif self.ticks >= self.horizon:
            self.end = "timeout"
