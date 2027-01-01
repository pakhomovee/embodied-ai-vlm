"""240 Hz evidence, scorer and independent perturbation gate for Home Copy."""

from dataclasses import dataclass
from math import cos, radians

import numpy as np

FIXED = "gripper_link"
MOVING = "moving_jaw_so101_v1_link"
MIN_IMPULSE = 1e-8
DOT_MIN = cos(radians(1.5))
HOLD = 720
DWELL = 120
HORIZON = 10800


class Block:
    def __init__(self, entity):
        import sapien
        self.entity = entity
        self.body = entity.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        (hull,) = self.body.get_collision_shapes()
        m = hull.local_pose.to_transformation_matrix()
        self.vertices = (hull.vertices * hull.scale) @ m[:3, :3].T + m[:3, 3]
        self.half = abs(self.vertices).max(axis=0)

    @property
    def pose(self):
        return self.entity.pose

    def low(self):
        m = self.pose.to_transformation_matrix()
        return float((self.vertices @ m[2, :3]).min() + m[2, 3])

    def quiet(self):
        v, w = self.body.linear_velocity, self.body.angular_velocity
        return v @ v <= 0.0001 and w @ w <= 0.2**2


@dataclass(slots=True)
class Evidence:
    grip: bool = False
    fixed: float = 0.0
    moving: float = 0.0
    on_green: bool = False
    green_table: bool = False
    red_table: bool = False
    red_clear: bool = True
    green_clear: bool = True
    hand_table: bool = False

    @property
    def tower(self):
        return self.on_green and self.green_table


class Contacts:
    """Keep physical evidence separate from task success and filtering."""

    def __init__(self, sim):
        self.scene = sim.scene
        self.red = Block(sim.cubes[0])
        self.green = Block(sim.cubes[1]) if len(sim.cubes) > 1 else None
        self.table = next(
            c for c in sim.scene.physx_system.rigid_static_components if c.entity.name == "laminate"
        )
        self.arm = {l: l.name for l in sim.arm.links}

    def measure(self):
        e = Evidence()
        fixed, moving = [], []
        red, green = self.red.body, self.green.body if self.green else None
        for contact in self.scene.get_contacts():
            a, b = contact.bodies
            if a == red or b == red:
                is_red = True
                sign, other = (1, b) if a == red else (-1, a)
            elif green is not None and (a == green or b == green):
                is_red = False
                sign, other = (1, b) if a == green else (-1, a)
            else:
                if a == self.table and b in self.arm or b == self.table and a in self.arm:
                    e.hand_table |= any(p.separation <= 1e-5 for p in contact.points)
                continue
            if other == self.table:
                supported = any(
                    p.separation <= 1e-5 and sign * p.normal[2] >= 0.9 for p in contact.points
                )
                if is_red:
                    e.red_table |= supported
                else:
                    e.green_table |= supported
            elif other == green and is_red:
                m = self.green.pose.to_transformation_matrix()
                ax = int(abs(m[2, :3]).argmax())
                up = m[:3, ax] * np.sign(m[2, ax])
                if self.red.pose.p[2] > m[2, 3]:
                    for p in contact.points:
                        n = sign * p.normal
                        if (
                            p.separation <= 1e-5
                            and n[2] >= 0.9
                            and n @ up > 0.9
                            and abs((p.position - m[:3, 3]) @ up - self.green.half[ax]) <= 0.001
                        ):
                            e.on_green = True
                            break
            elif other in self.arm:
                name = self.arm[other]
                for p in contact.points:
                    normal = p.normal
                    load = float(abs(normal @ p.impulse))
                    if p.separation <= 1e-5 or load > MIN_IMPULSE:
                        if is_red:
                            e.red_clear = False
                        else:
                            e.green_clear = False
                    if is_red and load > MIN_IMPULSE:
                        if name == FIXED:
                            fixed.append(normal * sign)
                            e.fixed += load
                        elif name == MOVING:
                            moving.append(normal * sign)
                            e.moving += load
        e.grip = any(a @ b < 0 for a in fixed for b in moving)
        return e


class Gate:
    def __init__(self):
        self.yes = self.no = 0
        self.suppressed = False
        self.events = []

    def step(self, e, tick):
        self.yes = self.yes + 1 if e.grip else 0
        self.no = 0 if e.grip else self.no + 1
        old = self.suppressed
        if self.yes >= 8:
            self.suppressed = True
        if self.no >= 8 and not e.tower:
            self.suppressed = False
        if self.suppressed != old:
            self.events.append((tick, self.suppressed))


class Score:
    def __init__(self):
        self.ticks = self.dwell = self.best = 0
        self.first_grasp = self.first_lift = self.first_placement = None
        self.won = False
        self.starts = np.empty(HOLD + 1, np.int32)
        self.ps = np.empty((HOLD + 1, 3), float)
        self.qs = np.empty((HOLD + 1, 4), float)
        self.n = 0

    def lift(self, p, q):
        # Compact only when a previous candidate was invalidated.
        n = self.n
        q = np.asarray(q, dtype=float)
        q /= np.sqrt(q @ q)
        if n:
            d = self.ps[:n] - p
            good = (np.einsum("ij,ij->i", d, d) <= 0.003**2) & (abs(self.qs[:n] @ q) >= DOT_MIN)
            if not good.all():
                count = int(good.sum())
                for buf in (self.starts, self.ps, self.qs):
                    buf[:count] = buf[:n][good]
                n = count
        self.ps[n] = p
        self.qs[n] = q
        self.starts[n] = self.ticks
        self.n = n + 1
        self.dwell = self.ticks - int(self.starts[0])
        self.won = self.dwell >= HOLD

    def step(self, e, red, green):
        self.ticks += 1
        if e.grip and self.first_grasp is None:
            self.first_grasp = self.ticks
        if green is None:
            if e.grip and red.low() >= 0.05:
                if self.first_lift is None:
                    self.first_lift = self.ticks
                pose = red.pose
                self.lift(pose.p, pose.q)
            else:
                self.n = self.dwell = 0
        else:
            if e.grip and self.first_lift is None and red.low() >= 0.05:
                self.first_lift = self.ticks
            if e.tower and self.first_grasp is not None:
                if self.first_placement is None:
                    self.first_placement = self.ticks
                stable = e.red_clear and e.green_clear and red.quiet() and green.quiet()
            else:
                stable = False
            self.dwell = self.dwell + 1 if stable else 0
            self.won = self.dwell >= DWELL
        self.best = max(self.best, self.dwell)

    @property
    def done(self):
        return self.won or self.ticks >= HORIZON
