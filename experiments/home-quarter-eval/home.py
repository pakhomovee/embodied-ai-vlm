"""One-clock Home Copy harness shared by all controllers. No hardware backend."""

import os
from collections import deque
from observation import View, Contact
from copy import deepcopy
from dataclasses import asdict, dataclass
from functools import lru_cache
from math import cos, radians, sin
from pathlib import Path

import numpy as np
import sapien
from scripts.mt01_home_scene import STARTS
from so101.simulator import home_copy
from so101.simulator.home_copy import PILOT, HomeCopy

from geometry import BASE, valid_pair
from scoring import FIXED, MOVING, Contacts, Gate, Score

RUN = Path(os.environ["HOME_RUN"])
RESET = {
    "lift": [8.16, -89.46, 88.48, 71.62, 7.98, 22.41],
    "stack": [3.14, -93.87, 92.35, 71.37, 3.92, 22.72],
}
STRESS = {"native": 0.0, "moderate": 0.0, "strong": 1.0, "large": 1.5, "extreme": 2.0}
# HomeCopy copies the arm section on construction. No changes to shared calibration.
home_copy.default_station = lru_cache(1)(home_copy.default_station)


def sample_blocks(task, rng):
    blocks = []
    for color in ("red", "green")[: 1 + (task == "stack")]:
        yaw = rng.uniform(-180.0, 180.0)
        a = radians(yaw)
        margin = 14.5 * (abs(cos(a)) + abs(sin(a)))
        x, y = rng.uniform([168 + margin, -81 + margin], [332 - margin, 85 - margin])
        if blocks and not valid_pair(blocks[0][1:3], (x, y), radians(blocks[0][-1]), a):
            return None
        blocks.append((color, float(x), float(y), float(yaw)))
    return blocks


@dataclass(frozen=True)
class Case:
    task: str
    seed: int
    tier: str = "native"
    fixed: int = -1
    event: str = "reset"
    index: int = -1
    blocks: tuple = ()
    family: str = ""
    joint: bool = False
    physics: bool = False
    visual: bool = False
    variant: int = 0
    boundary: str = ""

    def rng(self, channel):
        return np.random.default_rng([self.seed, int(self.task == "stack"), channel, self.variant])

    def layout(self):
        if self.blocks:
            return self.blocks
        if self.fixed >= 0:
            return tuple((k, *v, 0.0) for k, v in STARTS[self.task][self.fixed].items())
        rng = self.rng(10)
        for _ in range(100):
            blocks = sample_blocks(self.task, rng)
            if blocks:
                return tuple(blocks)
        raise RuntimeError("bad region")


class Setup:
    """Episode constants. Calibration transforms reported to physical degrees."""

    def __init__(self, c):
        self.cfg = cfg = deepcopy(PILOT)
        self.base = BASE.copy()
        self.start = np.array(RESET[c.task])
        self.g = np.ones(5)
        self.c = np.zeros(5)
        self.jaw_bias = self.sigma = 0.0
        self.shift_px = np.zeros(2)
        self.brightness = 1.0
        self.extra_delay = 0
        self.mu = np.ones(3)
        if c.joint:
            r = c.rng(11)
            self.g = r.uniform(0.94, 1.06, 5)
            self.c = r.uniform(-6, 6, 5)
            if r.random() < 1 / 3:
                s = r.uniform(-12, 26)
                self.start += [
                    r.uniform(-16, 16),
                    s,
                    r.uniform(-7, 7) - 0.25 * s,
                    r.uniform(-8, 8) - 0.30 * s,
                    r.uniform(-18, 18),
                    r.uniform(-2, 9),
                ]
            self.start[:5] = self.g * self.start[:5] + self.c
        if c.family in ("transfer", "combined"):
            r = c.rng(12)
            self.extra_delay = int(r.integers(2, 7))
            cfg["servo"]["delay_ticks"] = (
                np.array(cfg["servo"]["delay_ticks"]) + self.extra_delay
            ).tolist()
            self.shift_px = r.uniform(-6, 6, 2)
            cfg["marks_uv"] = (np.asarray(cfg["marks_uv"]) + self.shift_px).tolist()
            self.brightness = r.uniform(0.80, 1.10)
            self.jaw_bias = r.uniform(-1.5, 1.5)
        if c.family in ("contact", "combined") or c.physics:
            self.mu = c.rng(13).uniform(0.7, 1.3, 3)
            if c.boundary.startswith("mu"):
                self.mu[:] = float(c.boundary[2:])
            for key, factor in zip(("wood_contact", "jaw_contact", "table_contact"), self.mu):
                a, b, restitution = cfg[key]
                cfg[key] = [float(a * factor), float(b * factor), restitution]
        if c.physics:
            r = c.rng(14)
            self.base[:2] += r.uniform(-5, 5, 2)
            if r.random() < 1 / 3:
                self.base += r.uniform(-1, 1, 3) * [7, 7, 5.5]
            cfg["cube_density"] = r.uniform(385, 715)
            for key in ("stiffness", "damping"):
                cfg["servo"][key] = (np.array(cfg["servo"][key]) * r.uniform(0.8, 1.2, 6)).tolist()
            self.jaw_bias = r.uniform(-2, 2)
            self.sigma = r.uniform(0, 0.35)

    def limits(self, sim):
        low, high = ((sim.bounds - sim.zero[:, None]) / sim.scale[:, None]).T
        self.jaw = np.array([low[5], high[5]])
        self.jstep = 0.10 * (high[5] - low[5])
        self.open = low[5] + 0.48 * (high[5] - low[5])
        self.closed = low[5] + self.jstep
        # Public physical travel only. Requests are never clipped by the harness.
        self.lower, self.upper = low[:5], high[:5]
        self.scale=sim.scale.copy()
        self.zero=sim.zero.copy()
        self.angle_bounds=sim.bounds.copy()
        self.encoder_ranges=np.asarray(sim.servo.encoder_ranges).copy()

    def sensor_state(self, state, noise):
        """Console-facing degrees and jaw. Physical measurements in View remain privileged."""
        obs = np.array(state, dtype=np.float64, copy=True)
        obs[:5] = (obs[:5] - self.c) / self.g + noise
        obs[5] = np.clip(np.round(obs[5] + self.jaw_bias, 1), 0, 100)
        return obs

    def details(self):
        return {
            k: v.tolist() if isinstance(v, np.ndarray) else v
            for k, v in vars(self).items()
            if k != "cfg"
        } | {"density": self.cfg["cube_density"], "servo": self.cfg["servo"]}


class Motor:
    def __init__(self, case):
        self.tier = case.tier
        mult = STRESS[self.tier]
        moderate = self.tier == "moderate"
        b = np.array([3, 10, 8, 3, 6]) * mult if not moderate else np.full(5, 5.0)
        s = np.array([1.5, 5, 5, 3, 5]) * mult if not moderate else np.full(5, 0.1)
        r = case.rng(21)
        self.bias = r.uniform(-b, b)
        self.max_delay = 4 if moderate else round(4 * mult)
        self.delay = int(r.integers(self.max_delay + 1))
        if case.boundary in ("positive", "negative", "cross", "reverse", "lag"):
            signs = {
                "positive": 1,
                "negative": -1,
                "cross": np.array([1, -1, 1, -1, 1]),
                "reverse": np.array([-1, 1, -1, 1, -1]),
            }
            if case.boundary in signs:
                self.bias = signs[case.boundary] * b
            self.delay = self.max_delay
        self.queue = deque()
        self.raw = case.rng(22).normal(size=(1350, 5)) * s
        if mult:
            from scipy.signal import lfilter

            self.raw[1:] *= 0.6
            self.raw = lfilter([1.0], [1.0, -0.8], self.raw, axis=0)
        self.gate = Gate()
        self.clips = self.suppressed = 0

    def arrival(self, p, i, setup):
        self.queue.append(p.copy())
        arriving = self.queue.popleft() if len(self.queue) > self.delay else setup.start[:5]
        return self.perturb(arriving,i,setup)

    def drain(self,i,setup):
        # During a nominal label branch, only requests already in flight
        # belong to the FIFO. At early takeovers the reset fill still arrives.
        arriving=self.queue.popleft() if i>=self.delay else setup.start[:5]
        return self.perturb(arriving,i,setup)

    def perturb(self,arriving,i,setup):
        off = self.gate.suppressed
        self.suppressed += int(off)
        target = arriving + self.bias
        if not off:
            target += self.raw[i]
        delivered = target
        self.clips += int(np.any((target < setup.lower) | (target > setup.upper)))
        return arriving, delivered


def pose_mm(pose):
    m = pose.to_transformation_matrix().astype(float)
    m[:3, 3] *= 1000
    return m


class World:
    def __init__(
        self, case, *, visuals=False, timed=True, audit=False, factory=HomeCopy, before_settle=None
    ):
        self.case = case
        self.blocks = case.layout()
        self.setup = u = Setup(case)
        self.motor = Motor(case)
        self.audit = audit
        self.trace = []
        self.detail = []
        self.joints = np.empty((10800,32),dtype=np.float64) if audit=="all" else None
        self.ticks = []
        self.native_requests=[]
        self.peak_jaw=0.
        self.pressure_count=0
        if audit=="all":
            self.drives=np.empty((10800,6),float)
            self.encoders=np.empty((1350,6),float)
            self.pending=np.zeros((1350,41),float)
            self.counters=np.empty((10800,6),np.int32)
            self.pressures=[]
        self.score = Score()
        self.i = 0
        self.close = False
        self.history = None
        self.sim = sim = factory(
            [(color, x, y, 0) for color, x, y, _ in self.blocks],
            start=u.start.copy(),
            config=u.cfg,
            visuals=visuals,
            timed_phone=visuals and timed,
            timed_wrist=visuals and timed,
            yaw_deg=[row[-1] for row in self.blocks],
        )
        if case.physics:
            root = sim.arm.root_pose
            sim.arm.set_root_pose(sapien.Pose(root.p + (u.base - BASE) * 0.001, root.q))
        u.limits(sim)
        self.contacts = Contacts(sim)
        if audit=="all":
            from contact_audit import Manifolds
            self.manifolds=Manifolds(self.contacts)
        self.red, self.green = self.contacts.red, self.contacts.green
        self.links = {link.name: link for link in sim.arm.links}
        if before_settle is not None:
            before_settle(self)
        sim.step(None, ticks=120)
        self.e = self.contacts.measure()
        self.last = sim.state[:5].copy()
        self.jaw_target = float(np.clip(sim.state[5], 0, 100))
        self.sense = case.rng(23).normal(size=(1351, 5)) * u.sigma
        if audit=="all":
            # Observe the public native drive inputs after encoder conversion,
            # mechanical travel bounds and HomeServo. Do not bypass the servo.
            drive=sim._drive
            tick=self.score
            targets=self.drives
            def monitor(data):
                targets[tick.ticks]=data
                drive(data)
            sim._drive=monitor

    def physical_load(self):
        # Contacts are unordered. Sum the actual per-point contributions
        # with one rounded result per channel. No tolerance, quantization or
        # sorting by scene-local object IDs is involved. Forces remain in N.
        from math import fsum
        table,green,red,self_load,fixed_down,moving_down=[],[],[],[],[],[]
        if self.sim.scene is not None:
            arm=self.contacts.arm
            base=self.green.body if self.green else None
            block=self.red.body
            for pair in self.sim.scene.get_contacts():
                left,right=pair.bodies
                if left in arm and right in arm:
                    target=self_load
                elif left in arm or right in arm:
                    other=left if right in arm else right
                    if other==block:
                        name=arm[left if left in arm else right]
                        sign=1 if left==block else -1
                        for point in pair.points:
                            pressure=abs(float(point.impulse@point.normal))
                            down=max(0.,-sign*float(point.normal[2]))*pressure
                            if name==FIXED:fixed_down.append(down)
                            if name==MOVING:moving_down.append(down)
                        continue
                    if other!=self.contacts.table and other!=base:continue
                    target=green if other==base else table
                elif base is not None and (left==block and right==base or right==block and left==base):
                    target=red
                else:continue
                target.extend(abs(float(p.impulse@p.normal)) for p in pair.points)
        return tuple(240*fsum(x) for x in (table,green,red,self_load,fixed_down,moving_down))

    def view(self):
        sim = self.sim
        q, dq = sim.state, sim.arm.get_qvel()
        tool = self.links["gripper_frame_link"]
        e = self.e
        # Copy numbers only. In particular, no simulator references, clocks,
        # servo targets, calibration perturbations or sensor buffers can escape.
        red=pose_mm(self.red.pose)
        green=pose_mm(self.green.pose) if self.green else None
        bottom=1000*self.red.low()
        top=2*green[2,3]-1000*self.green.low() if self.green else None
        return View(self.case.task,q[:5],np.rad2deg(dq[:5]),float(q[5]),
            float(dq[5]/sim.scale[5]),float(sim.arm.get_qpos()[6]*1000),
            red,green,self.red.body.linear_velocity*1000,self.red.body.angular_velocity,
            self.green.body.linear_velocity*1000 if self.green else None,
            self.green.body.angular_velocity if self.green else None,
            pose_mm(tool.entity_pose),tool.linear_velocity*1000,tool.angular_velocity,
            pose_mm(self.links[FIXED].entity_pose),pose_mm(self.links[MOVING].entity_pose),
            Contact(bool(e.grip),float(e.fixed),float(e.moving),bool(e.on_green),
              bool(e.green_table),bool(e.red_table),bool(e.red_clear),bool(e.green_clear),bool(e.hand_table),*self.physical_load()),
            self.setup.base,self.setup.lower,self.setup.upper,
            sim.arm.compute_passive_force(True,False)[:5],bottom,top)

    def step(self, requested, close, *, phase="", mode="live", hook=None):
        if self.score.done:
            raise RuntimeError("terminal state")
        current_load=240.*max(self.e.fixed,self.e.moving)
        self.pressure_count=self.pressure_count+1 if current_load>120. else 0
        self.peak_jaw=max(self.peak_jaw,current_load)
        u, m = self.setup, self.motor
        a = np.asarray(requested, dtype=float)
        if a.shape != (5,) or not np.isfinite(a).all():
            raise ValueError("invalid physical target")
        p = a.copy()
        before = self.sim.state if self.audit else None
        if self.history is not None:
            self.history.append((self.i,p.copy(),bool(close)))
        self.close = bool(close)
        self.jaw_target += np.clip(
            (u.closed if close else u.open) - self.jaw_target, -u.jstep, u.jstep
        )
        self.last = p
        off = m.gate.suppressed
        if mode == "live":
            pending, applied = m.arrival(p, self.i, u)
        elif mode == "pending":
            pending, applied = m.drain(self.i,u)
        elif mode == "direct":
            pending = applied = p
        else:
            raise ValueError(mode)
        self.delivered=applied.copy()
        action = np.empty(6)
        action[:5] = applied
        action[5] = self.jaw_target
        if self.audit:
            h = pose_mm(self.links["gripper_frame_link"].entity_pose)
            rel = h[:3, :3].T @ (self.red.pose.p * 1000 - h[:3, 3])
            self.trace.append(
                (
                    self.i,
                    phase,
                    *before,
                    *a,
                    *p,
                    *pending,
                    *m.raw[self.i],
                    *m.bias,
                    *applied,
                    self.jaw_target,
                    self.close,
                    off,
                    *self.red.pose.p,
                    *self.red.pose.q,
                    *(self.green.pose.p if self.green else (0, 0, 0)),
                    *self.sim.servo.command,
                    *self.sim.arm.get_qvel(),
                    self.score.dwell,
                    self.e.grip,
                    self.e.fixed,
                    self.e.moving,
                    self.e.tower,
                    self.e.hand_table,
                    *rel,
                    *h[:3, 3],
                    self.sim.arm.get_qpos()[6],
                )
            )
        if self.audit=="all":
            n=len(m.queue)
            self.pending[self.i,0]=n
            if n:
                self.pending[self.i,1:1+5*n]=np.asarray(m.queue).reshape(-1)
            self.pressures.append(self.physical_load())
        for t in range(8):
            if hook is not None:
                hook(self, t)
            self.sim.step(action if t == 0 else None, ticks=1)
            self.e = e = self.contacts.measure()
            self.score.step(e, self.red, self.green)
            m.gate.step(e, self.score.ticks)
            if t==0 and self.audit:
                self.native_requests.append(self.sim.servo.request.copy())
            if self.audit and self.audit!="branch":
                self.ticks.append(
                    (
                        e.grip,
                        e.fixed,
                        e.moving,
                        e.red_table,
                        e.green_table,
                        e.on_green,
                        e.red_clear,
                        e.green_clear,
                        e.hand_table,
                        m.gate.suppressed,
                        self.score.dwell,
                        *self.red.pose.p,
                        *self.red.pose.q,
                    )
                )
                if self.audit == "all":
                    red, green = self.red, self.green
                    a=self.sim.arm
                    s=self.sim.servo
                    if t==0:
                        self.encoders[self.i]=s.request
                    j=self.score.ticks-1
                    self.manifolds.save(j,e)
                    self.counters[j]=[self.sim.tick,m.gate.yes,m.gate.no,self.score.best,self.score.n,int(self.score.won)]
                    q=self.joints[j]
                    q[:7]=a.get_qpos();q[7:14]=a.get_qvel()
                    q[14:20]=s.command;q[20:26]=s.position;q[26:]=s.speed
                if self.audit in ("run","all"):
                    red,green=self.red,self.green
                    self.detail.append(
                        (
                            red.low(),
                            *red.body.linear_velocity,
                            *red.body.angular_velocity,
                            *(
                                (
                                    *green.pose.p,
                                    *green.pose.q,
                                    *green.body.linear_velocity,
                                    *green.body.angular_velocity,
                                )
                                if green
                                else ()
                            ),
                        )
                    )
            if self.score.done:
                break
        self.i += 1
        return action

    def report(self):
        s, m = self.score, self.motor
        return dict(
            case=asdict(self.case),
            blocks=self.blocks,
            ok=s.won,
            ticks=s.ticks,
            grasp=s.first_grasp,
            lift=s.first_lift,
            placement=s.first_placement,
            dwell=s.best,
            red=self.red.pose.p.tolist(),
            green=self.green.pose.p.tolist() if self.green else None,
            delay=m.delay,
            bias=m.bias.tolist(),
            requests_beyond_travel=m.clips,peak_sampled_jaw_N=self.peak_jaw,
            gate=m.gate.events,
            jitter_off=m.suppressed,
            setup=self.setup.details(),
        )

    def tape(self):
        if self.audit!="all":raise RuntimeError("full audit disabled")
        return dict(commands=np.asarray([r[:1]+r[2:] for r in self.trace],float),
            phase=np.asarray([r[1] for r in self.trace],dtype='U16'),
            ticks=np.asarray(self.ticks,float),detail=np.asarray(self.detail,float),
            joints=self.joints[:self.score.ticks].copy(),
            counters=self.counters[:self.score.ticks].copy(),
            contact_hashes=self.manifolds.hashes[:self.score.ticks].copy(),
            contact_stats=self.manifolds.sums[:self.score.ticks].copy(),
            drives=self.drives[:self.score.ticks].copy(),
            native=self.encoders[:self.i].copy(),
            queued=self.pending[:self.i].copy(),pressures=np.asarray(self.pressures,float))

    def save(self, path):
        if self.audit=="all":
            np.savez_compressed(path,**self.tape())
            return
        np.savez_compressed(
            path,
            commands=np.array([r[:1] + r[2:] for r in self.trace], float),
            phase=np.array([r[1] for r in self.trace]),
            ticks=np.array(self.ticks, float),
            detail=np.array(self.detail, float),
        )
