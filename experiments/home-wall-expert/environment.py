"""The wall environment. Same live, causal motor channel for all controllers."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from geometry import CAP, LIMITS, fk
from params import EpisodeParams, NoStart, WallEnvConfig, rng
from plant import create, readback
from scoring import (
    FIXED,
    FRAME,
    MOVING,
    TABLE,
    Contacts,
    Evidence,
    JitterGate,
    Score,
    Tolerance,
    pose_mm,
)
from vision import Views


class InvalidReset(ValueError):
    pass


@dataclass(frozen=True)
class Action:
    """5 reported follower angles and immediate close intent."""

    arm: np.ndarray
    close: bool


@dataclass(frozen=True)
class State:
    params: EpisodeParams
    i: int
    ticks: int
    remaining: int
    q: np.ndarray
    dq: np.ndarray
    gravity: np.ndarray
    jaw: float
    flex: float
    mass: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    cap: np.ndarray
    last: np.ndarray
    jaw_target: float
    close: bool
    e: Evidence
    history: tuple
    tol: Tolerance
    shell: tuple
    side_loads: dict
    pad_peak: np.ndarray
    grip_hulls: tuple
    recent_hits: int = 0
    recent_table: bool = False
    recent_opposition: bool = False
    recent_support: tuple = ()
    hull_starts: tuple = ()

    def pending(self):
        """Reconstruct only the controllable targets, excluding the private noise process."""
        d = self.params.dynamics
        n = d.delay
        if n == 0:
            return ()
        sent = [h[0] for h in self.history[-n:]]
        start = np.array(self.params.layout.start[:5]) * d.gain + d.offset
        return tuple([start] * (n - len(sent)) + sent)

    def action(self, physical, close):
        p = np.clip(
            physical,
            np.maximum(self.lower, self.last - self.cap),
            np.minimum(self.upper, self.last + self.cap),
        )
        d = self.params.dynamics
        return Action((p - d.offset) / d.gain, bool(close))


class Motor:
    def __init__(self, p, noise_seed, tail=None):
        self.p = p
        d = p.dynamics
        self.bias = np.asarray(d.bias)
        self.g = np.asarray(d.gain)
        self.c = np.asarray(d.offset)
        self.delay = d.delay
        self.initial = np.array(p.layout.start[:5]) * self.g + self.c
        self.queue = deque([self.initial.copy() for _ in range(d.delay)])
        self.gate = JitterGate(p)
        self.noise_seed = noise_seed
        self.raw = rng(noise_seed, 27).normal(size=(p.horizon // 8, 5)) * d.sigma
        self.tail = tail
        if tail is not None:
            step, seed = tail
            if not (0 <= step < len(self.raw)) or seed < 0:
                raise ValueError("invalid innovation boundary")
            # Draw fresh standard innovations only. Applying the AR filter
            # afterwards retains the exact state through the boundary.
            self.raw[step:] = rng(seed, 27).normal(size=self.raw[step:].shape) * d.sigma
        if d.rho:
            self.raw[1:] *= (1 - d.rho**2) ** 0.5
            self.raw = lfilter([1.0], [1.0, -d.rho], self.raw, axis=0)
        self.measure = rng(noise_seed, 28).normal(size=(p.horizon // 8 + 1, 5)) * d.readout_sigma
        self.nclip = 0
        self.off = 0

    def arrive(self, i, issued, low, high):
        self.queue.append(issued.copy())
        arriving = self.queue.popleft()
        off = self.gate.suppressed
        self.off += off
        desired = arriving + self.bias
        if not off:
            desired += self.raw[i]
        arrived = desired.clip(low, high)
        self.nclip += int(np.count_nonzero(desired != arrived))
        return arriving, off, arrived


def physical_inventory(p, sim, e):
    """Recount distinct settled actors by their immutable physical roles."""
    if len(sim.cubes) != 8 + p.n or len({id(c) for c in sim.cubes}) != 8 + p.n:
        raise InvalidReset("duplicate or missing actor")
    labels = []
    for i, c in enumerate(sim.cubes):
        color, index = c.name.rsplit("_", 1)
        if int(index) != i:
            raise InvalidReset("physical cube ID mismatch")
        labels.append(color)
    if tuple(labels[:8]) != p.colors or tuple(labels[8:]) != p.target:
        raise InvalidReset("physical role or color mismatch")
    available = Counter(
        labels[i] for i in range(8) if e.support(i, TABLE) and e.quiet[i] and e.clear(i)
    )
    required = Counter(labels[8:])
    if required - available:
        raise InvalidReset(f"insufficient settled inventory {dict(required - available)}")
    return dict(available=dict(available), required=dict(required))


class RouteUnresolved(RuntimeError):
    """A failed finite search is not a reason to silently redraw an episode."""


def check_initial(p, e):
    if e.hand_table or e.touched:
        raise InvalidReset("initial robot contact")
    if not e.quiet.all():
        raise InvalidReset("unsettled")
    b, _ = p.blocks()
    delta = e.pos - np.array([[x, y, (z + 0.5) * 29] for _, x, y, z in b])
    if np.max(abs(delta)) > 0.55:
        raise InvalidReset("displaced at reset")
    if np.min(e.rot[:, 2, 2]) < 0.999:
        raise InvalidReset("tilt at reset")
    if any(not e.support(i, TABLE) for i in range(8)):
        raise InvalidReset("loose cube unsupported")
    for i, (col, z) in enumerate(p.cells):
        if not e.support(i + 8, TABLE if not z else i + 7):
            raise InvalidReset("reference support")
    if np.min(e.close_by[:8]) < 39:
        raise InvalidReset("hand near supply")


class WallCopyTask:
    """Reset by constructing a fresh instance. No global seed, simulator or IO state."""

    def __init__(
        self,
        config: WallEnvConfig | EpisodeParams,
        *,
        noise_seed=None,
        motor_tail=None,
        mode="deferred",
        tol=None,
        recorder=None,
        variant=0,
        limit=400,
        read_back=False,
        survey_only=False,
    ):
        if mode not in ("native", "deferred"):
            raise ValueError("use native or deferred camera delivery")
        direct = isinstance(config, EpisodeParams)
        if noise_seed is None and direct:
            raise ValueError("separate noise_seed required with an episode record")
        self.noise_seed = noise_seed if noise_seed is not None else config.seed
        self.rejected = []
        for attempt in range(1 if direct else limit):
            self.variant = variant + attempt
            try:
                p = config.check() if direct else config.sample(self.variant)
                d = p.dynamics
                q = np.asarray(p.layout.start[:5]) * d.gain + d.offset
                h = fk(d.base, q)
                # A known vertex of the fixed pad must clear the tabletop.
                if h[2, 3] + h[2, :3] @ [0.81, 0.4, 6.28] < -0.05:
                    raise InvalidReset("initial fixed pad below table")
                sim = create(p, mode)
                contacts = Contacts(sim)
                cameras = Views(sim, p, self.noise_seed, lambda params=p: create(params, "shadow"))
                for _ in range(15):
                    sim.step(ticks=8)
                    cameras.capture(sim)
                initial = contacts.read()
                check_initial(p, initial)
                self.inventory = physical_inventory(p, sim, initial)
                if read_back:
                    readback(sim, p)
                break
            except (InvalidReset, NoStart) as error:
                if direct:
                    raise
                self.rejected.append(str(error))
        else:
            raise InvalidReset("reset attempts exhausted " + str(self.rejected))
        self.p = p
        self.sim = sim
        self.contacts = contacts
        fixed = contacts.links[FRAME].entity_pose.inv() * contacts.links[FIXED].entity_pose
        shell = []
        fixed_cloud = []
        for shape in contacts.links[FIXED].get_collision_shapes():
            m = pose_mm(fixed * shape.local_pose)
            vs = shape.vertices * shape.scale * 1000 @ m[:3, :3].T + m[:3, 3]
            fixed_cloud.append(vs)
            if vs[:, 2].min() < -32:
                shell.append((np.round(vs.min(0), 1), np.round(vs.max(0), 1)))
        self.shell = tuple(shell)
        moving_cloud = []
        for shape in contacts.links[MOVING].get_collision_shapes():
            m = pose_mm(shape.local_pose)
            moving_cloud.append(shape.vertices * shape.scale * 1000 @ m[:3, :3].T + m[:3, 3])
        # Retain part boundaries in the existing gripper mesh. Approximate
        # a finger and the higher camera housing separately during planning.
        sizes = [len(q) for q in fixed_cloud + moving_cloud]
        self.hull_starts = tuple(map(int, np.cumsum([0] + sizes[:-1])))
        self.grip_hulls = (np.vstack(fixed_cloud), np.vstack(moving_cloud))
        for group in self.grip_hulls:
            group.flags.writeable = False
        self.cameras = cameras
        self.score = Score(p, initial, tol)
        self.motor = m = Motor(p, self.noise_seed, motor_tail)
        lo, hi = ((sim.bounds - sim.zero[:, None]) / sim.scale[:, None]).T
        self.lo = np.maximum(lo[:5], LIMITS[:, 0])
        self.hi = np.minimum(hi[:5], LIMITS[:, 1])
        self.lower, self.upper = p.dynamics.bounds(self.lo, self.hi)
        self.cap = m.g * CAP
        self.jstep = 0.1 * (hi[5] - lo[5])
        self.open = lo[5] + 0.48 * (hi[5] - lo[5])
        self.closed = lo[5] + self.jstep
        self.close = False
        self.jaw_target = float(sim.state[5].clip(0, 100))
        self.last = sim.state[:5].clip(self.lower, self.upper)
        self.i = 0
        self.e = initial
        self.history = deque(maxlen=100)
        self.side_loads = {}
        self.recent_hits = 0
        self.recent_table = False
        self.recent_opposition = False
        self.recent_support = list(initial.on[:8])
        self.peak = np.zeros_like(initial.load)
        self.pairs = np.zeros((16, 11), dtype=np.float32)
        self.recorder = recorder
        self.stop = None
        # Survey-only construction can report incomplete paths to the reset
        # diagnostics. Every ordinary controller must pass the full check.
        self.route = None
        if not survey_only:
            self.validate_route()
        if recorder is not None:
            recorder.reset(self)

    def validate_route(self):
        from preflight import HandHull

        if self.route is None:
            self.route = HandHull(self).sequence()
        witness = self.route["witness"]
        if not self.route["complete"] or len(witness) != self.p.n:
            raise RouteUnresolved(
                f"sampled geometric route incomplete {len(witness)}/{self.p.n}, draw {self.variant}"
            )
        if (
            len(set(k["body"] for k in witness)) != self.p.n
            or any(self.p.colors[k["body"]] != self.p.target[k["cell"]] for k in witness)
            or sorted(k["cell"] for k in witness) != list(range(self.p.n))
        ):
            raise InvalidReset("invalid body assignment")
        return self.route

    @property
    def done(self):
        return self.score.end is not None or self.stop is not None

    def state(self):
        """Current privileged teacher feedback. No reference to the motor wrapper."""
        q = self.sim.state
        return State(
            self.p,
            self.i,
            self.score.ticks,
            self.p.horizon - self.score.ticks,
            q[:5].copy(),
            np.degrees(self.sim.arm.get_qvel()[:5]),
            self.sim.arm.compute_passive_force(True, False)[:5].astype(float),
            float(q[5]),
            float(self.sim.arm.get_qpos()[6] * 1000),
            self.contacts.masses.copy(),
            self.lower.copy(),
            self.upper.copy(),
            self.cap.copy(),
            self.last.copy(),
            self.jaw_target,
            self.close,
            self.e,
            tuple(self.history),
            self.score.g.tol,
            self.shell,
            self.side_loads.copy(),
            self.peak.copy(),
            self.grip_hulls,
            self.recent_hits,
            self.recent_table,
            self.recent_opposition,
            tuple(self.recent_support),
            self.hull_starts,
        )

    def feedback(self):
        m = self.motor
        measured = self.sim.state.copy()
        measured[:5] = (measured[:5] - m.c) / m.g + m.measure[self.i]
        measured[5] = np.clip(np.round(measured[5] + self.p.dynamics.jaw_bias, 1), 0, 100)
        return measured

    def observe(self, *, privileged=False, normalized=False):
        if self.done:
            raise RuntimeError("episode over")
        images, t = self.cameras.read(self.sim)
        obs = dict(
            rgb=images,
            state=np.r_[self.feedback(), float(self.close)].astype(np.float32),
            history=self.pairs.copy(),
            exposure_tick=t,
            delivery_tick=t + 13,
            control=self.i,
        )
        if privileged:
            obs["episode"] = self.p.privileged_context(normalized=normalized)
        return obs

    def step(self, action: Action, *, expert=False, hook=None):
        """A single 30 Hz action. The caller explicitly requests the next observation."""
        if self.done:
            raise RuntimeError("episode already over")
        if self.i == 0 and self.route is None:
            self.validate_route()
        sim = self.sim
        m = self.motor
        request = np.asarray(action.arm, dtype=float)
        if request.shape != (5,) or not np.isfinite(request).all():
            raise ValueError("bad arm command")
        if not isinstance(action.close, (bool, np.bool_)):
            raise ValueError("required binary grip")
        physical = m.g * request + m.c
        issued = physical.clip(self.lower, self.upper)
        if expert:
            if (abs(physical - self.last) > self.cap + 1e-6).any():
                raise ValueError("expert slew exceeded")
            if (abs(physical - issued) > 1e-6).any():
                raise ValueError("expert joint bounds")
        reported = (issued - m.c) / m.g
        self.close = bool(action.close)
        self.jaw_target += float(
            np.clip(
                (self.closed if self.close else self.open) - self.jaw_target, -self.jstep, self.jstep
            )
        )
        arriving, off, applied = m.arrive(self.i, issued, self.lo, self.hi)
        cmd = np.r_[applied, self.jaw_target]
        if self.recorder is not None:
            self.recorder.control(self, request, issued, arriving, off, cmd)
        self.last = issued
        self.peak.fill(0.0)
        self.side_loads = {}
        self.recent_hits = 0
        self.recent_table = False
        self.recent_opposition = False
        self.recent_support = [(1 << 17) - 1] * 8
        for t in range(8):
            if hook is not None:
                hook(self, t)
            sim.step(cmd if t == 0 else None, ticks=1)
            self.cameras.capture(sim)
            self.e = e = self.contacts.read()
            # Aggregate current-interval physical contacts. These are read
            # only at the next 30 Hz decision, never between servo samples.
            for ix, mask in enumerate(self.recent_support):
                self.recent_support[ix] = mask & e.on[ix]
            self.recent_hits |= e.touched
            self.recent_table |= e.hand_table
            self.recent_opposition |= e.grip != -1
            np.maximum(self.peak, e.load, out=self.peak)
            for pair, impulse in e.lateral.items():
                self.side_loads[pair] = max(self.side_loads.get(pair, 0.0), 240.0 * impulse)
            self.score.step(e)
            m.gate.step(e, self.score.ticks)
            if self.recorder is not None:
                self.recorder.tick(self)
            if self.done:
                break
        self.i += 1
        q = self.feedback()
        self.pairs[:-1] = self.pairs[1:]
        self.pairs[-1, :5] = reported
        self.pairs[-1, 5:10] = q[:5]
        self.pairs[-1, -1] = 1
        self.history.append(
            (
                issued.copy(),
                sim.state.copy(),
                self.close,
                e.grip,
                e.hand[:3, 3].copy(),
                e.pos[:8].copy(),
                e.touched,
                e.hand_table,
            )
        )
        return self.score.end
